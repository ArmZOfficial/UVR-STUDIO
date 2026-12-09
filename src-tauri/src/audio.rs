use hound::{SampleFormat, WavSpec, WavWriter};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::path::Path;
use symphonia::core::audio::SampleBuffer;
use symphonia::core::codecs::DecoderOptions;
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::probe::Hint;

#[derive(Debug, Clone, Serialize)]
pub struct AudioInfo {
    pub path: String,
    pub filename: String,
    pub sample_rate: u32,
    pub channels: usize,
    pub duration_sec: f64,
    pub size_bytes: u64,
    pub codec: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct WaveformData {
    pub peaks: Vec<f32>,
    pub rms: Vec<f32>,
    pub duration_sec: f64,
    pub sample_rate: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MixStemInput {
    pub path: String,
    pub gain: f32,
    pub muted: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct MixExportResult {
    pub output_path: String,
    pub duration_sec: f64,
    pub sample_rate: u32,
    pub peak_db: f32,
    pub size_bytes: u64,
}

fn probe_with_fallback(path: &Path) -> Result<symphonia::core::probe::ProbeResult, String> {
    let mut hint = Hint::new();
    let has_ext = path.extension().and_then(|e| e.to_str()).is_some();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let file = File::open(path).map_err(|e| format!("Cannot open audio file: {e}"))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    match symphonia::default::get_probe().format(
        &hint,
        mss,
        &FormatOptions::default(),
        &MetadataOptions::default(),
    ) {
        Ok(res) => Ok(res),
        Err(first_err) if has_ext => {
            // Retry without extension hint in case the file extension doesn't match its container
            // (e.g. an M4A/WAV downloaded and renamed to .mp3).
            let file2 = File::open(path).map_err(|e| format!("Cannot open audio file: {e}"))?;
            let mss2 = MediaSourceStream::new(Box::new(file2), Default::default());
            symphonia::default::get_probe()
                .format(
                    &Hint::new(),
                    mss2,
                    &FormatOptions::default(),
                    &MetadataOptions::default(),
                )
                .map_err(|_| format!("Unsupported or unreadable audio format: {first_err}"))
        }
        Err(e) => Err(format!("Unsupported or unreadable audio format: {e}")),
    }
}

pub fn probe_audio(path: &str) -> Result<AudioInfo, String> {
    let p = Path::new(path);
    let meta = std::fs::metadata(p).map_err(|e| format!("Cannot read file metadata: {e}"))?;
    let probed = probe_with_fallback(p)?;

    let format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| "No audio track found in file".to_string())?;

    let params = &track.codec_params;
    let sample_rate = params.sample_rate.unwrap_or(44100);
    let channels = params.channels.map(|c| c.count()).unwrap_or(2);
    let duration_sec = match (params.n_frames, params.sample_rate) {
        (Some(frames), Some(sr)) if sr > 0 => frames as f64 / sr as f64,
        _ => 0.0,
    };

    let filename = p
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("audio")
        .to_string();

    Ok(AudioInfo {
        path: path.to_string(),
        filename,
        sample_rate,
        channels,
        duration_sec,
        size_bytes: meta.len(),
        codec: format!("{:?}", params.codec),
    })
}

/// Decode an audio file to interleaved stereo f32 samples (and return sample_rate).
fn decode_to_stereo_f32(path: &str) -> Result<(Vec<f32>, u32), String> {
    let p = Path::new(path);
    let probed = probe_with_fallback(p)?;

    let mut format = probed.format;
    let track = format
        .default_track()
        .ok_or_else(|| format!("No audio track in '{path}'"))?;
    let track_id = track.id;
    let sample_rate = track.codec_params.sample_rate.unwrap_or(44100);
    let est_frames = track.codec_params.n_frames.unwrap_or(0) as usize;

    let mut decoder = symphonia::default::get_codecs()
        .make(&track.codec_params, &DecoderOptions::default())
        .map_err(|e| format!("Decoder init failed: {e}"))?;

    let mut out = Vec::with_capacity(est_frames.saturating_mul(2));
    let mut sample_buf: Option<SampleBuffer<f32>> = None;

    loop {
        let packet = match format.next_packet() {
            Ok(p) => p,
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(_) => break,
        };

        if packet.track_id() != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(d) => d,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(_) => break,
        };

        let spec = *decoded.spec();
        let ch = spec.channels.count().max(1);
        let frames = decoded.frames();

        if sample_buf
            .as_ref()
            .map_or(true, |b| b.capacity() < frames * ch)
        {
            sample_buf = Some(SampleBuffer::<f32>::new(decoded.capacity() as u64, spec));
        }

        let buf = sample_buf.as_mut().unwrap();
        buf.copy_interleaved_ref(decoded);
        let samples = buf.samples();

        if ch == 2 {
            out.extend_from_slice(samples);
        } else if ch == 1 {
            for &s in samples {
                out.push(s);
                out.push(s);
            }
        } else {
            for frame in samples.chunks_exact(ch) {
                out.push(frame[0]);
                out.push(frame[1]);
            }
        }
    }

    Ok((out, sample_rate))
}

/// Fast native Rust waveform peak + RMS computation (runs in milliseconds even on huge WAVs).
pub fn compute_waveform(path: &str, num_bins: usize) -> Result<WaveformData, String> {
    let bins = num_bins.clamp(64, 4096);
    let (samples, sample_rate) = decode_to_stereo_f32(path)?;
    let total_frames = samples.len() / 2;
    let duration_sec = if sample_rate > 0 {
        total_frames as f64 / sample_rate as f64
    } else {
        0.0
    };

    if total_frames == 0 {
        return Ok(WaveformData {
            peaks: vec![0.0; bins],
            rms: vec![0.0; bins],
            duration_sec: 0.0,
            sample_rate,
        });
    }

    let mut peaks = vec![0.0f32; bins];
    let mut rms = vec![0.0f32; bins];
    let frames_per_bin = (total_frames as f64 / bins as f64).max(1.0);

    for b in 0..bins {
        let start = (b as f64 * frames_per_bin) as usize;
        let end = (((b + 1) as f64 * frames_per_bin) as usize).min(total_frames);
        if start >= end {
            continue;
        }
        let mut max_amp = 0.0f32;
        let mut sum_sq = 0.0f64;
        let count = (end - start) as f64;
        for f in start..end {
            let l = samples[f * 2];
            let r = samples[f * 2 + 1];
            let mono = 0.5 * (l.abs() + r.abs());
            if mono > max_amp {
                max_amp = mono;
            }
            sum_sq += (mono as f64) * (mono as f64);
        }
        peaks[b] = max_amp.min(1.0);
        rms[b] = (sum_sq / count).sqrt().min(1.0) as f32;
    }

    Ok(WaveformData {
        peaks,
        rms,
        duration_sec,
        sample_rate,
    })
}

/// Native Rust 24-bit lossless WAV stem mixdown with gentle safety limiting.
pub fn export_mix_wav(
    stems: Vec<MixStemInput>,
    master_gain: f32,
    output_path: &str,
) -> Result<MixExportResult, String> {
    let active: Vec<MixStemInput> = stems
        .into_iter()
        .filter(|s| !s.muted && s.gain > 0.0001)
        .collect();

    if active.is_empty() {
        return Err("No active (unmuted) stems selected for export.".to_string());
    }

    let mut decoded_tracks: Vec<(Vec<f32>, f32)> = Vec::with_capacity(active.len());
    let mut sample_rate = 44100u32;
    let mut max_len = 0usize;

    for (idx, stem) in active.iter().enumerate() {
        let (samples, sr) = decode_to_stereo_f32(&stem.path)?;
        if idx == 0 {
            sample_rate = sr;
        }
        if samples.len() > max_len {
            max_len = samples.len();
        }
        decoded_tracks.push((samples, stem.gain * master_gain));
    }

    let mut mixed = vec![0.0f32; max_len];
    for (track, gain) in &decoded_tracks {
        for (dst, &src) in mixed.iter_mut().zip(track.iter()) {
            *dst += src * *gain;
        }
    }

    // Measure peak and prevent harsh digital clipping
    let mut peak = 0.0f32;
    for &s in &mixed {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
    }
    let scale = if peak > 0.995 { 0.995 / peak } else { 1.0 };

    if let Some(parent) = Path::new(output_path).parent() {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Failed to create output directory: {e}"))?;
    }

    let spec = WavSpec {
        channels: 2,
        sample_rate,
        bits_per_sample: 24,
        sample_format: SampleFormat::Int,
    };

    let mut writer =
        WavWriter::create(output_path, spec).map_err(|e| format!("Failed to create WAV: {e}"))?;

    const MAX_I24: f32 = 8_388_607.0;
    for s in mixed {
        let clamped = (s * scale).clamp(-1.0, 1.0);
        let q = (clamped * MAX_I24).round() as i32;
        writer
            .write_sample(q)
            .map_err(|e| format!("WAV write error: {e}"))?;
    }
    writer
        .finalize()
        .map_err(|e| format!("WAV finalize error: {e}"))?;

    let size_bytes = std::fs::metadata(output_path).map(|m| m.len()).unwrap_or(0);
    let final_peak = (peak * scale).max(1e-6);
    let peak_db = 20.0 * final_peak.log10();

    Ok(MixExportResult {
        output_path: output_path.to_string(),
        duration_sec: (max_len / 2) as f64 / sample_rate.max(1) as f64,
        sample_rate,
        peak_db: (peak_db * 10.0).round() / 10.0,
        size_bytes,
    })
}
