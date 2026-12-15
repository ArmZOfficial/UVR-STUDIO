"""
UTWO UVR Studio — Stem-Aware Music Analysis (Key, BPM, Time Signature)

Leverages already-separated stems when available for higher MIR accuracy:
- Key detection: uses harmonic stems (Bass + Piano + Guitar + Other) or
  temporally smoothed harmonic CQT chroma of Instrumental (no vocal vibrato or
  broadband drum noise), with tuning compensation, log-compressed chroma,
  multi-profile tonal correlation (Sha'ath + EDMA + Temperley), modal third/sixth
  contrast, and bass/cadence root disambiguation.
- BPM & beat tracking: always analyzes the Instrumental track — using the
  separated Instrumental stem directly when available, or reconstructing the
  full Instrumental mix from all non-vocal instrument stems (Drums + Bass +
  Guitar + Piano + Other) in 4/6-stem mode (strictly excluding vocals), with
  multi-band (kick + snare + mel) onsets, autocorrelation parabolic refinement,
  and octave/compound-alias suppression.
- Time signature (4/4, 3/4, 6/8, 5/4, 7/8): combines beat-synchronous rhythmic
  accent periodicity, harmonic/chord-change periodicity (excess phase-folded
  variance + autocorrelation), and sub-beat duple-vs-triple subdivision energy.
"""

from __future__ import annotations

import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter

ANALYSIS_SR = 22050
HOP_LENGTH = 512
MAX_ANALYSIS_SEC = 150.0

# Enharmonic spellings matching standard DAW / music-theory conventions
MAJOR_KEYS = ["C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MINOR_KEYS = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B"]

# Camelot Wheel notation (index 0 = C, ..., 11 = B)
CAMELOT_MAJOR = ["8B", "3B", "10B", "5B", "12B", "7B", "2B", "9B", "4B", "11B", "6B", "1B"]
CAMELOT_MINOR = ["5A", "12A", "7A", "2A", "9A", "4A", "11A", "6A", "1A", "8A", "3A", "10A"]

# Proven key-finding pitch-class profiles (C-rooted)
# 1. Sha'ath (KeyFinder — tuned for modern recorded pop/EDM/rock)
_SHAATH_MAJOR = np.array([6.6, 2.0, 3.5, 2.3, 4.3, 4.0, 2.5, 5.2, 2.4, 3.7, 2.3, 3.4], dtype=np.float64)
_SHAATH_MINOR = np.array([6.5, 2.8, 3.5, 5.4, 2.6, 3.5, 2.5, 5.2, 4.0, 2.7, 4.3, 3.2], dtype=np.float64)

# 2. EDMA / Natural-Minor Pop profile (handles modern i-VI-III-VII & i-iv-v without classical leading-tone bias)
_EDMA_MAJOR = np.array([1.00, 0.29, 0.50, 0.28, 0.62, 0.56, 0.30, 0.78, 0.31, 0.55, 0.33, 0.45], dtype=np.float64)
_EDMA_MINOR = np.array([1.00, 0.29, 0.49, 0.69, 0.28, 0.56, 0.30, 0.78, 0.54, 0.31, 0.62, 0.35], dtype=np.float64)

# 3. Temperley (2007)
_TEMP_MAJOR = np.array([5.0, 2.0, 3.5, 2.0, 4.5, 4.0, 2.0, 4.5, 2.0, 3.5, 1.5, 4.0], dtype=np.float64)
_TEMP_MINOR = np.array([5.0, 2.0, 3.5, 4.5, 2.0, 4.0, 2.0, 4.5, 3.5, 2.0, 2.8, 3.2], dtype=np.float64)


def _zscore(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    std = float(np.std(v))
    if std < 1e-12:
        return np.zeros_like(v)
    return (v - float(np.mean(v))) / std


def _build_profile_bank(major_prof: np.ndarray, minor_prof: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (12, 12) z-scored pitch-class template matrices for major and minor keys."""
    maj = np.stack([_zscore(np.roll(major_prof, shift)) for shift in range(12)], axis=0)
    mnr = np.stack([_zscore(np.roll(minor_prof, shift)) for shift in range(12)], axis=0)
    return maj, mnr


_BANK_SHAATH = _build_profile_bank(_SHAATH_MAJOR, _SHAATH_MINOR)
_BANK_EDMA = _build_profile_bank(_EDMA_MAJOR, _EDMA_MINOR)
_BANK_TEMP = _build_profile_bank(_TEMP_MAJOR, _TEMP_MINOR)


def _load_mono(path: str, target_sr: int = ANALYSIS_SR, max_sec: float = MAX_ANALYSIS_SEC) -> np.ndarray:
    """Fast mono loader (soundfile + soxr resample, with portable ffmpeg fallback for M4A/AAC)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    data: np.ndarray
    sr: int
    try:
        info = sf.info(str(p))
        sr = int(info.samplerate)
        total_frames = int(info.frames)
        max_frames = int(max_sec * sr) if max_sec > 0 else total_frames
        start_frame = 0
        if total_frames > max_frames and max_frames > 0:
            start_frame = min(int(12.0 * sr), max(0, (total_frames - max_frames) // 2))
        data, sr = sf.read(
            str(p),
            start=start_frame,
            frames=min(total_frames - start_frame, max_frames) if max_frames > 0 else -1,
            dtype="float32",
            always_2d=True,
        )
        y = np.mean(data, axis=1, dtype=np.float32)
    except Exception:
        ffmpeg_bin = os.environ.get("FFMPEG_BINARY") or "ffmpeg"
        cmd = [
            ffmpeg_bin,
            "-v",
            "error",
            "-i",
            str(p),
            "-t",
            str(int(max_sec)),
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-f",
            "f32le",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        y = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        sr = target_sr

    if y.size == 0:
        return np.zeros(target_sr, dtype=np.float32)

    if sr != target_sr:
        try:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr, res_type="soxr_lq")
        except Exception:
            y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)

    return np.ascontiguousarray(y, dtype=np.float32)


def _align_and_mix(tracks: list[tuple[np.ndarray, float]]) -> np.ndarray:
    """Weighted mix of mono arrays trimmed to common length."""
    if not tracks:
        return np.zeros(ANALYSIS_SR, dtype=np.float32)
    n = min(len(y) for y, _ in tracks)
    out = np.zeros(n, dtype=np.float32)
    for y, w in tracks:
        out += y[:n] * float(w)
    peak = float(np.max(np.abs(out))) if out.size else 0.0
    if peak > 1e-6:
        out = out / peak
    return out


def _rms(y: np.ndarray) -> float:
    if y.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(y, dtype=np.float64))))


def _band_onset_envelopes(
    y: np.ndarray, sr: int = ANALYSIS_SR, hop_length: int = HOP_LENGTH
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (combined, low_kick, mid_snare, mel_full) onset strength envelopes."""
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    def _flux(mask: np.ndarray) -> np.ndarray:
        sub = np.log1p(10.0 * S[mask, :])
        diff = np.diff(sub, axis=1, prepend=sub[:, :1])
        env = np.mean(np.maximum(0.0, diff), axis=0)
        p95 = float(np.percentile(env, 95)) if env.size else 1.0
        return (env / (p95 + 1e-8)).astype(np.float64)

    low_mask = (freqs >= 25.0) & (freqs <= 165.0)
    mid_mask = (freqs > 165.0) & (freqs <= 2500.0)
    high_mask = (freqs > 2500.0) & (freqs <= 8500.0)

    o_low = _flux(low_mask)
    o_mid = _flux(mid_mask)
    o_high = _flux(high_mask)

    mel_spec = librosa.feature.melspectrogram(S=S**2, sr=sr, n_mels=64, fmin=30.0, fmax=8000.0)
    o_mel = librosa.onset.onset_strength(S=librosa.power_to_db(mel_spec, ref=np.max), sr=sr, hop_length=hop_length)
    o_mel = o_mel / (float(np.percentile(o_mel, 95)) + 1e-8)

    n = min(len(o_low), len(o_mid), len(o_high), len(o_mel))
    o_low = o_low[:n]
    o_mid = o_mid[:n]
    o_high = o_high[:n]
    o_mel = o_mel[:n]

    # Emphasize kick + snare (low + mid) over hi-hats so compound/subdivided hats
    # don't pull tempo onto 1.5x polyrhythmic aliases.
    o_combined = 0.35 * o_mel + 0.36 * o_low + 0.25 * o_mid + 0.04 * o_high
    return o_combined, o_low, o_mid, o_mel


def _detect_key(
    y_harm: np.ndarray,
    y_bass: np.ndarray | None = None,
    sr: int = ANALYSIS_SR,
    hop_length: int = HOP_LENGTH,
    suppress_percussion: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    """
    Detect musical key, mode, Camelot code, tuning Hz, confidence, and runner-up key.
    Also returns the computed CQT chroma matrix so time-signature analysis can reuse it.
    """
    if _rms(y_harm) < 1e-5:
        return (
            {
                "key": "Unknown",
                "key_short": "—",
                "root": "",
                "mode": "",
                "camelot": "",
                "alt_key": None,
                "alt_camelot": None,
                "key_confidence": 0.0,
                "tuning_hz": 440.0,
            },
            np.zeros((12, 1), dtype=np.float32),
        )

    # 1. Tuning estimation (handles A=432Hz / slightly detuned tracks)
    try:
        tuning = float(librosa.estimate_tuning(y=y_harm, sr=sr, bins_per_octave=36))
        tuning = max(-0.5, min(0.5, tuning))
    except Exception:
        tuning = 0.0
    tuning_hz = round(440.0 * (2.0 ** (tuning / 12.0)), 1)

    # 2. High-resolution CQT chroma across 6 octaves (C1..C7)
    chroma_raw = librosa.feature.chroma_cqt(
        y=y_harm,
        sr=sr,
        hop_length=hop_length,
        fmin=librosa.note_to_hz("C1"),
        n_octaves=6,
        bins_per_octave=36,
        tuning=tuning,
        norm=None,
    )

    # Fast temporal median filter suppresses transient drum hits in ~2ms (vs ~6s full-STFT HPSS!)
    if suppress_percussion and chroma_raw.shape[1] >= 9:
        chroma_smooth = median_filter(chroma_raw, size=(1, 9))
    elif chroma_raw.shape[1] >= 5:
        chroma_smooth = median_filter(chroma_raw, size=(1, 5))
    else:
        chroma_smooth = chroma_raw

    # Logarithmic energy compression (CENS-inspired) prevents bass root + fifth overtones
    # from swamping upper-voice major/minor thirds and sixths.
    p90 = float(np.percentile(chroma_smooth, 90)) if chroma_smooth.size else 1.0
    chroma_comp = np.log1p(8.0 * chroma_smooth / (p90 + 1e-8))
    # Per-frame L2 normalization for balanced harmonic contribution
    col_norms = np.linalg.norm(chroma_comp, axis=0, keepdims=True) + 1e-8
    chroma_norm = chroma_comp / col_norms

    # Frame energy weights (gate out silence / quiet fades)
    rms_frames = librosa.feature.rms(y=y_harm, frame_length=2048, hop_length=hop_length)[0]
    n_frames = min(chroma_norm.shape[1], rms_frames.shape[0])
    chroma_norm = chroma_norm[:, :n_frames]
    rms_frames = rms_frames[:n_frames]

    if n_frames == 0:
        return (
            {
                "key": "Unknown",
                "key_short": "—",
                "root": "",
                "mode": "",
                "camelot": "",
                "alt_key": None,
                "alt_camelot": None,
                "key_confidence": 0.0,
                "tuning_hz": tuning_hz,
            },
            chroma_raw,
        )

    rms_thresh = float(np.percentile(rms_frames, 20))
    active_mask = rms_frames >= max(rms_thresh, 1e-4)
    if not np.any(active_mask):
        active_mask = np.ones(n_frames, dtype=bool)

    weights = np.where(active_mask, np.sqrt(np.maximum(rms_frames, 0.0)), 0.0)
    w_sum = float(np.sum(weights))
    chroma_vec = (chroma_norm @ weights) / w_sum if w_sum > 1e-9 else np.mean(chroma_norm, axis=1)
    chroma_prob = np.maximum(chroma_vec, 0.0)
    chroma_prob = chroma_prob / (float(np.sum(chroma_prob)) + 1e-9)

    # 3. Low-register bass chroma for root / relative Major-Minor disambiguation
    bass_src = y_bass if (y_bass is not None and _rms(y_bass) > 5e-4) else y_harm
    try:
        bass_chroma = librosa.feature.chroma_cqt(
            y=bass_src,
            sr=sr,
            hop_length=hop_length,
            fmin=librosa.note_to_hz("C1"),
            n_octaves=2.5,
            bins_per_octave=36,
            tuning=tuning,
            norm=None,
        )
        if bass_chroma.shape[1] >= 7:
            bass_chroma = median_filter(bass_chroma, size=(1, 7))
        bn = min(bass_chroma.shape[1], len(weights))
        bw = weights[:bn]
        bw_sum = float(np.sum(bw))
        bass_vec = (bass_chroma[:, :bn] @ bw) / bw_sum if bw_sum > 1e-9 else np.mean(bass_chroma, axis=1)
    except Exception:
        bass_vec = chroma_vec.copy()

    bass_prob = np.maximum(bass_vec, 0.0)
    bass_prob = bass_prob / (float(np.sum(bass_prob)) + 1e-9)

    # 4. Opening + closing phrase chroma (songs strongly open and/or resolve on the tonic chord)
    active_idx = np.flatnonzero(active_mask)
    edge_len = max(1, int(len(active_idx) * 0.08))
    start_idx = active_idx[:edge_len]
    end_idx = active_idx[-edge_len:]
    start_vec = np.mean(chroma_norm[:, start_idx], axis=1)
    end_vec = np.mean(chroma_norm[:, end_idx], axis=1)
    edge_vec = 0.55 * start_vec + 0.45 * end_vec
    edge_prob = np.maximum(edge_vec, 0.0)
    edge_prob = edge_prob / (float(np.sum(edge_prob)) + 1e-9)

    # Opening/closing bass root (super strong tie-breaker for C Major vs A Minor!)
    if "bass_chroma" in locals() and bass_chroma.shape[1] >= n_frames:
        b_edge = 0.55 * np.mean(bass_chroma[:, start_idx], axis=1) + 0.45 * np.mean(bass_chroma[:, end_idx], axis=1)
        b_edge = np.maximum(b_edge, 0.0)
        b_edge_prob = b_edge / (float(np.sum(b_edge)) + 1e-9)
    else:
        b_edge_prob = bass_prob

    # 5. Multi-profile correlation across all 24 keys
    c_z = _zscore(chroma_vec)

    def _corr(bank: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        maj_b, mnr_b = bank
        return (maj_b @ c_z) / 12.0, (mnr_b @ c_z) / 12.0

    sh_maj, sh_mnr = _corr(_BANK_SHAATH)
    ed_maj, ed_mnr = _corr(_BANK_EDMA)
    tp_maj, tp_mnr = _corr(_BANK_TEMP)

    maj_base = 0.45 * ed_maj + 0.35 * sh_maj + 0.20 * tp_maj
    mnr_base = 0.45 * ed_mnr + 0.35 * sh_mnr + 0.20 * tp_mnr

    candidates: list[dict[str, Any]] = []
    for pc in range(12):
        dom = (pc + 7) % 12
        tonic_evidence = (
            0.16 * float(bass_prob[pc])
            + 0.04 * float(bass_prob[dom])
            + 0.14 * float(b_edge_prob[pc])
            + 0.08 * float(edge_prob[pc])
        )

        # Modal color intervals: 3rd (most decisive), 6th, and 7th
        maj3 = float(chroma_prob[(pc + 4) % 12])
        min3 = float(chroma_prob[(pc + 3) % 12])
        maj6 = float(chroma_prob[(pc + 9) % 12])
        min6 = float(chroma_prob[(pc + 8) % 12])

        # Opening/closing triad third check (distinguishes Am opening vs C opening!)
        edge_maj3 = float(edge_prob[(pc + 4) % 12])
        edge_min3 = float(edge_prob[(pc + 3) % 12])

        modal_maj = 0.55 * (maj3 - min3) + 0.25 * (maj6 - min6) + 0.25 * (edge_maj3 - edge_min3)
        modal_min = -modal_maj

        maj_score = float(maj_base[pc]) + tonic_evidence + modal_maj
        mnr_score = float(mnr_base[pc]) + tonic_evidence + modal_min

        candidates.append(
            {
                "pc": pc,
                "mode": "major",
                "root": MAJOR_KEYS[pc],
                "key": f"{MAJOR_KEYS[pc]} Major",
                "key_short": MAJOR_KEYS[pc],
                "camelot": CAMELOT_MAJOR[pc],
                "score": maj_score,
                "raw_corr": float(maj_base[pc]),
            }
        )
        candidates.append(
            {
                "pc": pc,
                "mode": "minor",
                "root": MINOR_KEYS[pc],
                "key": f"{MINOR_KEYS[pc]} Minor",
                "key_short": f"{MINOR_KEYS[pc]}m",
                "camelot": CAMELOT_MINOR[pc],
                "score": mnr_score,
                "raw_corr": float(mnr_base[pc]),
            }
        )

    candidates.sort(key=lambda item: item["score"], reverse=True)
    best = candidates[0]
    second = candidates[1]

    margin = max(0.0, best["score"] - second["score"])
    corr_term = max(0.0, min(1.0, (best["raw_corr"] - 0.18) / 0.62))
    margin_term = max(0.0, min(1.0, margin / 0.12))
    confidence = round(0.55 * corr_term + 0.45 * margin_term, 3)

    return (
        {
            "key": best["key"],
            "key_short": best["key_short"],
            "root": best["root"],
            "mode": best["mode"],
            "camelot": best["camelot"],
            "alt_key": second["key"] if margin < 0.09 else None,
            "alt_camelot": second["camelot"] if margin < 0.09 else None,
            "key_confidence": confidence,
            "tuning_hz": tuning_hz,
        },
        chroma_norm,
    )


def _refine_tempo_autocorr(
    oenv: np.ndarray,
    o_pulse: np.ndarray | None = None,
    sr: int = ANALYSIS_SR,
    hop_length: int = HOP_LENGTH,
    min_bpm: float = 58.0,
    max_bpm: float = 195.0,
) -> tuple[float, float]:
    """Estimate BPM via onset autocorrelation with musical log-normal prior and parabolic refinement."""
    n = len(oenv)
    if n < 32:
        return 120.0, 0.0

    fps = sr / float(hop_length)

    def _norm_ac(sig: np.ndarray) -> np.ndarray:
        x = sig - float(np.mean(sig))
        fft_len = 1 << (2 * n - 1).bit_length()
        F = np.fft.rfft(x, n=fft_len)
        ac = np.fft.irfft(F * np.conj(F), n=fft_len)[:n]
        ac = ac / np.arange(n, 0, -1, dtype=np.float64)
        return ac / ac[0] if ac[0] > 1e-12 else np.zeros(n, dtype=np.float64)

    ac_main = _norm_ac(oenv)
    if o_pulse is not None and len(o_pulse) == n:
        ac_pulse = _norm_ac(o_pulse)
        ac = 0.55 * ac_main + 0.45 * ac_pulse
    else:
        ac = ac_main

    min_lag = max(2, int(math.floor(60.0 * fps / max_bpm)))
    max_lag = min(n // 2, int(math.ceil(60.0 * fps / min_bpm)))
    if max_lag <= min_lag + 2:
        return 120.0, 0.0

    lags = np.arange(min_lag, max_lag + 1, dtype=np.float64)
    bpms = 60.0 * fps / lags

    # Wide, gentle musical tempo prior centered at 114 BPM (lets 64–175 BPM win naturally)
    prior = np.exp(-0.5 * ((np.log2(bpms / 114.0)) / 0.62) ** 2)

    scores = np.zeros_like(lags)
    for idx, lag_f in enumerate(lags):
        L = int(lag_f)
        val = max(0.0, float(ac[L]))
        if 2 * L < n:
            val += 0.55 * max(0.0, float(ac[2 * L]))
        if 3 * L < n:
            val += 0.25 * max(0.0, float(ac[3 * L]))
        if 4 * L < n:
            val += 0.15 * max(0.0, float(ac[4 * L]))
        scores[idx] = val * prior[idx]

    best_idx = int(np.argmax(scores))
    best_lag = int(lags[best_idx])

    # Guard against 3:2 compound-meter alias (e.g., 6/8 at 72 BPM dotted-quarter triggering 108 BPM = 1.5x):
    # If lag 1.5 * best_lag has clearly stronger kick/snare autocorrelation than best_lag, prefer the true dotted-quarter lag!
    lag_15 = int(round(best_lag * 1.5))
    if lag_15 <= max_lag and o_pulse is not None and len(o_pulse) == n:
        ac_p = _norm_ac(o_pulse)
        if ac_p[lag_15] > max(0.18, ac_p[best_lag] * 1.35):
            best_lag = lag_15

    # Parabolic interpolation around ac[best_lag] for sub-frame BPM precision
    refined_lag = float(best_lag)
    if 1 <= best_lag < len(ac) - 1:
        y0, y1, y2 = float(ac[best_lag - 1]), float(ac[best_lag]), float(ac[best_lag + 1])
        d = y0 - 2.0 * y1 + y2
        if abs(d) > 1e-12 and y1 >= y0 and y1 >= y2:
            delta = 0.5 * (y0 - y2) / d
            refined_lag += max(-0.5, min(0.5, delta))

    bpm = 60.0 * fps / refined_lag
    raw_strength = max(0.0, min(1.0, float(ac[best_lag]) / 0.45))
    return bpm, raw_strength


def _detect_bpm_and_beats(
    oenv: np.ndarray,
    o_low: np.ndarray,
    o_mid: np.ndarray,
    sr: int = ANALYSIS_SR,
    hop_length: int = HOP_LENGTH,
) -> tuple[float, float, np.ndarray]:
    """Return (bpm, confidence, beat_frames)."""
    o_pulse = 0.60 * o_low + 0.40 * o_mid
    ac_bpm, ac_conf = _refine_tempo_autocorr(oenv, o_pulse=o_pulse, sr=sr, hop_length=hop_length)

    try:
        tempo_arr, beat_frames = librosa.beat.beat_track(
            onset_envelope=oenv,
            sr=sr,
            hop_length=hop_length,
            start_bpm=ac_bpm,
            tightness=115.0,
            trim=False,
        )
        bt_bpm = float(np.atleast_1d(tempo_arr)[0])
    except Exception:
        bt_bpm = ac_bpm
        beat_frames = np.array([], dtype=int)

    # Refine with robust median inter-beat interval (IBI) when beats are stable
    ibi_bpm = ac_bpm
    ibi_stability = 0.0
    if len(beat_frames) >= 8:
        beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=hop_length)
        ibis = np.diff(beat_times)
        med = float(np.median(ibis))
        if med > 0.15:
            inliers = ibis[np.abs(ibis - med) <= 0.15 * med]
            if len(inliers) >= max(6, int(0.55 * len(ibis))):
                ibi_bpm = 60.0 / float(np.mean(inliers))
                cv = float(np.std(inliers)) / (float(np.mean(inliers)) + 1e-9)
                ibi_stability = max(0.0, min(1.0, 1.0 - cv / 0.12))

    # Reconcile autocorrelation BPM and beat-tracked IBI BPM
    ratio = ibi_bpm / (ac_bpm + 1e-9)
    if 0.94 <= ratio <= 1.06:
        bpm = 0.65 * ac_bpm + 0.35 * ibi_bpm
    elif abs(ratio - 2.0) < 0.08 or abs(ratio - 0.5) < 0.05:
        def _pocket_dist(b: float) -> float:
            if 70.0 <= b <= 165.0:
                return 0.0
            return abs(math.log2(b / 114.0))

        bpm = ac_bpm if _pocket_dist(ac_bpm) <= _pocket_dist(ibi_bpm) else ibi_bpm
        try:
            _, beat_frames = librosa.beat.beat_track(
                onset_envelope=oenv,
                sr=sr,
                hop_length=hop_length,
                start_bpm=bpm,
                tightness=140.0,
                trim=False,
            )
        except Exception:
            pass
    else:
        bpm = ac_bpm if ac_conf >= 0.40 else (0.5 * bt_bpm + 0.5 * ibi_bpm)

    # Snap to clean integer if within ±0.22 BPM of an integer (standard DAW/metronome grid)
    nearest_int = round(bpm)
    if abs(bpm - nearest_int) <= 0.22:
        bpm = float(nearest_int)
    else:
        bpm = round(bpm, 1)

    confidence = round(max(0.0, min(1.0, 0.55 * ac_conf + 0.45 * ibi_stability)), 3)
    return float(bpm), confidence, np.asarray(beat_frames, dtype=int)


def _excess_phase_variance(seq: np.ndarray, period: int) -> float:
    """
    Unbiased bar-phase concentration score for folding a beat-synchronous feature
    modulo `period`. Returns the excess between-slot variance ratio above the
    random-permutation expectation (period - 1) / (N - 1).
    """
    n = len(seq)
    if n < period * 3:
        return 0.0
    z = _zscore(seq)
    total_var = float(np.var(z))
    if total_var < 1e-12:
        return 0.0

    slot_means = np.array([float(np.mean(z[r::period])) for r in range(period)], dtype=np.float64)
    slot_counts = np.array([len(z[r::period]) for r in range(period)], dtype=np.float64)
    between_var = float(np.sum(slot_counts * (slot_means**2)) / n)
    raw_eta2 = between_var / total_var
    expected_null = (period - 1.0) / max(1.0, n - 1.0)
    return max(0.0, raw_eta2 - expected_null)


def _beat_autocorr(seq: np.ndarray, lag: int) -> float:
    n = len(seq)
    if n <= lag + 2:
        return 0.0
    z = _zscore(seq)
    return float(np.mean(z[:-lag] * z[lag:]))


def _subbeat_triple_ratio(oenv: np.ndarray, beat_frames: np.ndarray) -> float:
    """
    Measure whether sub-beat onsets between consecutive beats fall on triple (1/3, 2/3)
    vs duple (1/2, 1/4, 3/4) subdivisions.
    Returns value in [0, 1]; > 0.58 strongly indicates compound (6/8 or 12/8) subdivision.
    """
    if len(beat_frames) < 8:
        return 0.0

    grid = np.linspace(0.0, 1.0, 12, endpoint=False)
    accum = np.zeros(12, dtype=np.float64)
    count = 0

    med_step = float(np.median(np.diff(beat_frames)))
    if med_step < 6.0:
        return 0.0

    for i in range(len(beat_frames) - 1):
        b0 = int(beat_frames[i])
        b1 = int(beat_frames[i + 1])
        step = b1 - b0
        if step < 6 or abs(step - med_step) > 0.25 * med_step or b1 >= len(oenv):
            continue
        seg = oenv[b0 : b1 + 1]
        xs = np.linspace(0.0, 1.0, len(seg))
        resampled = np.interp(grid, xs, seg)
        accum += resampled
        count += 1

    if count < 6:
        return 0.0

    prof = accum / count
    prof = np.maximum(0.0, prof - float(np.min(prof[1:])))

    duple = float(prof[6]) + 0.30 * float(prof[3] + prof[9])
    triple = 0.65 * float(prof[4] + prof[8])
    denom = duple + triple
    if denom < 1e-6:
        return 0.0
    return float(triple / denom)


def _detect_time_signature(
    oenv: np.ndarray,
    o_low: np.ndarray,
    o_mid: np.ndarray,
    chroma_norm: np.ndarray,
    y_bass: np.ndarray | None,
    beat_frames: np.ndarray,
    bpm: float,
    sr: int = ANALYSIS_SR,
    hop_length: int = HOP_LENGTH,
) -> dict[str, Any]:
    """Detect musical time signature (4/4, 3/4, 6/8, 5/4, 7/8) from beat-synchronous stem cues."""
    n_beats = len(beat_frames)
    if n_beats < 14:
        return {
            "time_signature": "4/4",
            "beats_per_bar": 4,
            "beat_unit": 4,
            "time_sig_confidence": 0.3,
        }

    # 1. Beat-synchronous rhythmic accents
    n_frames = len(oenv)
    b_low = np.zeros(n_beats, dtype=np.float64)
    b_mid = np.zeros(n_beats, dtype=np.float64)
    b_tot = np.zeros(n_beats, dtype=np.float64)

    for i, bf in enumerate(beat_frames):
        lo = max(0, int(bf) - 1)
        hi = min(n_frames, int(bf) + 2)
        if lo < hi:
            b_low[i] = float(np.max(o_low[lo:hi]))
            b_mid[i] = float(np.max(o_mid[lo:hi]))
            b_tot[i] = float(np.max(oenv[lo:hi]))

    # 2. Reuse already-computed CQT chroma for beat-synchronous harmonic novelty!
    try:
        valid_beats = np.clip(beat_frames, 0, chroma_norm.shape[1] - 1)
        beat_chroma = librosa.util.sync(chroma_norm, valid_beats, aggregate=np.mean)
        if beat_chroma.shape[1] > n_beats:
            beat_chroma = beat_chroma[:, -n_beats:]
        elif beat_chroma.shape[1] < n_beats:
            pad = np.repeat(beat_chroma[:, -1:], n_beats - beat_chroma.shape[1], axis=1)
            beat_chroma = np.concatenate([beat_chroma, pad], axis=1)

        norms = np.linalg.norm(beat_chroma, axis=0, keepdims=True) + 1e-8
        beat_chroma_n = beat_chroma / norms
        h_nov = np.zeros(n_beats, dtype=np.float64)
        h_nov[1:] = np.linalg.norm(beat_chroma_n[:, 1:] - beat_chroma_n[:, :-1], axis=0)
    except Exception:
        beat_chroma_n = None
        h_nov = np.zeros(n_beats, dtype=np.float64)

    # 3. Beat-synchronous bass change novelty (if Bass stem available)
    b_nov = np.zeros(n_beats, dtype=np.float64)
    if y_bass is not None and _rms(y_bass) > 5e-4:
        try:
            bass_c = librosa.feature.chroma_cqt(
                y=y_bass,
                sr=sr,
                hop_length=hop_length,
                fmin=librosa.note_to_hz("C1"),
                n_octaves=3,
                bins_per_octave=12,
            )
            valid_b = np.clip(beat_frames, 0, bass_c.shape[1] - 1)
            sync_b = librosa.util.sync(bass_c, valid_b, aggregate=np.mean)
            if sync_b.shape[1] > n_beats:
                sync_b = sync_b[:, -n_beats:]
            elif sync_b.shape[1] < n_beats:
                pad = np.repeat(sync_b[:, -1:], n_beats - sync_b.shape[1], axis=1)
                sync_b = np.concatenate([sync_b, pad], axis=1)
            sync_b = sync_b / (np.linalg.norm(sync_b, axis=0, keepdims=True) + 1e-8)
            b_nov[1:] = np.linalg.norm(sync_b[:, 1:] - sync_b[:, :-1], axis=0)
        except Exception:
            pass

    # 4. Score candidate bar periods m in {2, 3, 4, 5, 6, 7}
    period_scores: dict[int, float] = {}
    harm_scores: dict[int, float] = {}

    for m in (2, 3, 4, 5, 6, 7):
        r_var = (
            0.45 * _excess_phase_variance(b_low, m)
            + 0.30 * _excess_phase_variance(b_mid, m)
            + 0.25 * _excess_phase_variance(b_tot, m)
        )
        r_ac = max(
            0.0,
            0.45 * _beat_autocorr(b_low, m)
            + 0.30 * _beat_autocorr(b_mid, m)
            + 0.25 * _beat_autocorr(b_tot, m),
        )
        r_ac2 = max(0.0, 0.5 * _beat_autocorr(b_low, 2 * m) + 0.5 * _beat_autocorr(b_tot, 2 * m))
        r_score = 0.55 * r_var + 0.35 * r_ac + 0.10 * r_ac2

        h_var = _excess_phase_variance(h_nov, m)
        h_ac = max(0.0, _beat_autocorr(h_nov, m))
        if float(np.std(b_nov)) > 1e-6:
            h_var = 0.65 * h_var + 0.35 * _excess_phase_variance(b_nov, m)
            h_ac = 0.65 * h_ac + 0.35 * max(0.0, _beat_autocorr(b_nov, m))

        h_sim = 0.0
        if beat_chroma_n is not None and n_beats > m + 4:
            sim_m = float(np.mean(np.sum(beat_chroma_n[:, :-m] * beat_chroma_n[:, m:], axis=0)))
            sim_prev = float(np.mean(np.sum(beat_chroma_n[:, : -(m - 1)] * beat_chroma_n[:, (m - 1) :], axis=0)))
            sim_next = float(np.mean(np.sum(beat_chroma_n[:, : -(m + 1)] * beat_chroma_n[:, (m + 1) :], axis=0)))
            h_sim = max(0.0, sim_m - 0.5 * (sim_prev + sim_next))

        h_score = 0.50 * h_var + 0.35 * h_ac + 0.15 * h_sim

        harm_scores[m] = h_score
        period_scores[m] = 0.58 * r_score + 0.42 * h_score

    # 5. Sub-beat subdivision check (duple 1/2 vs triple 1/3, 2/3)
    triple_ratio = _subbeat_triple_ratio(oenv, beat_frames)

    s2 = period_scores[2]
    s3 = period_scores[3]
    s4 = period_scores[4]
    s5 = period_scores[5]
    s6 = period_scores[6]
    s7 = period_scores[7]

    eff_4 = max(s4, 0.85 * s2 + 0.35 * harm_scores[4])
    compound_subdivision = triple_ratio >= 0.59 and bpm <= 112.0
    six_over_three_gain = s6 - s3

    time_sig = "4/4"
    beats_per_bar = 4
    beat_unit = 4
    winner_score = eff_4
    runner_up = max(s3, s5, s6, s7)

    if s5 > max(eff_4, s3, s6, s7) * 1.18 and s5 > 0.08:
        time_sig = "5/4"
        beats_per_bar = 5
        beat_unit = 4
        winner_score = s5
        runner_up = max(eff_4, s3, s6, s7)
    elif s7 > max(eff_4, s3, s5, s6) * 1.22 and s7 > 0.08:
        time_sig = "7/8"
        beats_per_bar = 7
        beat_unit = 8
        winner_score = s7
        runner_up = max(eff_4, s3, s5, s6)
    elif compound_subdivision and eff_4 >= s3 * 0.90:
        time_sig = "6/8"
        beats_per_bar = 6
        beat_unit = 8
        winner_score = eff_4 + (triple_ratio - 0.5)
        runner_up = s3
    elif max(s3, s6) > eff_4 * 1.10 and max(s3, s6) > 0.05:
        if (s6 > s3 * 1.12 and bpm >= 120.0) or (triple_ratio >= 0.58 and bpm >= 115.0) or (six_over_three_gain > 0.06 and bpm >= 115.0):
            time_sig = "6/8"
            beats_per_bar = 6
            beat_unit = 8
            winner_score = s6
            runner_up = max(eff_4, s3)
        else:
            time_sig = "3/4"
            beats_per_bar = 3
            beat_unit = 4
            winner_score = s3
            runner_up = max(eff_4, s6 * 0.85)
    else:
        time_sig = "4/4"
        beats_per_bar = 4
        beat_unit = 4
        winner_score = eff_4
        runner_up = max(s3, s5, s6, s7)

    margin = max(0.0, winner_score - runner_up)
    rel_margin = margin / (winner_score + 1e-6) if winner_score > 1e-6 else 0.0
    conf = 0.45 + 0.55 * min(1.0, rel_margin * 1.8)
    if winner_score < 0.03:
        conf = min(conf, 0.5)
    conf = round(max(0.25, min(0.99, conf)), 3)

    return {
        "time_signature": time_sig,
        "beats_per_bar": beats_per_bar,
        "beat_unit": beat_unit,
        "time_sig_confidence": conf,
        "triple_subdivision_ratio": round(triple_ratio, 3),
    }


_INSTRUMENTAL_ALIASES = frozenset(
    {
        "instrumental",
        "inst",
        "no_vocals",
        "no vocals",
        "music",
        "accompaniment",
        "backing track",
        "backing_track",
    }
)

_VOCAL_STEM_NAMES = frozenset(
    {
        "vocals",
        "vocal",
        "lead vocals",
        "lead_vocals",
        "lead",
        "harmonies",
        "backing vocals",
        "backing_vocals",
        "backing",
        "adlibs",
        "acapella",
    }
)


def _is_instrumental_stem(name: str) -> bool:
    return name.strip().lower() in _INSTRUMENTAL_ALIASES


def _is_vocal_stem(name: str) -> bool:
    return name.strip().lower() in _VOCAL_STEM_NAMES


def analyze_stems(
    stems: list[dict[str, Any]] | None = None,
    fallback_path: str | None = None,
) -> dict[str, Any]:
    """
    Analyze musical Key, BPM, and Time Signature using the best available separated stems.
    BPM and beat tracking always prioritize the Instrumental track (either the direct
    Instrumental stem or the full reconstructed Instrumental mix of all non-vocal stems).
    """
    t0 = time.perf_counter()

    stem_entries: list[tuple[str, str, str]] = []
    stem_map_lower: dict[str, tuple[str, str]] = {}
    for s in stems or []:
        name = str(s.get("name", "")).strip()
        path = str(s.get("path", "")).strip()
        if name and path and Path(path).exists():
            lower = name.lower()
            if lower not in stem_map_lower:
                stem_entries.append((name, lower, path))
                stem_map_lower[lower] = (name, path)

    loaded: dict[str, np.ndarray] = {}

    def _get(name: str) -> np.ndarray | None:
        key = name.strip().lower()
        if key in loaded:
            return loaded[key]
        entry = stem_map_lower.get(key)
        if not entry:
            return None
        try:
            y = _load_mono(entry[1], target_sr=ANALYSIS_SR, max_sec=MAX_ANALYSIS_SEC)
            loaded[key] = y
            return y
        except Exception:
            return None

    used_stems: list[str] = []

    def _record_used(label: str) -> None:
        if label and label not in used_stems:
            used_stems.append(label)

    # Locate explicit Instrumental stem (case-insensitive + common aliases)
    y_inst: np.ndarray | None = None
    for orig_name, lower_name, _ in stem_entries:
        if _is_instrumental_stem(lower_name):
            cand = _get(orig_name)
            if cand is not None and _rms(cand) > 1e-4:
                y_inst = cand
                break

    y_bass = _get("Bass")

    # 1. Build optimal HARMONIC mix (for Key & chord-change novelty)
    harmonic_candidates = [("Piano", 1.0), ("Guitar", 1.0), ("Other", 0.9), ("Bass", 1.1)]
    harm_tracks: list[tuple[np.ndarray, float]] = []
    for name, w in harmonic_candidates:
        y = _get(name)
        if y is not None and _rms(y) > 3e-4:
            harm_tracks.append((y, w))
            _record_used(name)

    y_harm: np.ndarray | None = None
    suppress_percussion = False

    if harm_tracks:
        y_harm = _align_and_mix(harm_tracks)
    elif y_inst is not None:
        _record_used("Instrumental")
        y_harm = y_inst
        suppress_percussion = True

    # 2. Build INSTRUMENTAL track for BPM & Beat/Meter tracking
    # Priority 1: Direct Instrumental stem (2-stem / 3-stem chain)
    # Priority 2: Full reconstructed Instrumental (1:1 mix of all non-vocal stems in 4/6-stem mode)
    # Priority 3: Original source fallback (only if no instrumental/non-vocal stems exist)
    y_rhythm: np.ndarray | None = None
    bpm_source = "Original"
    bpm_stems: list[str] = []

    if y_inst is not None:
        y_rhythm = y_inst
        bpm_source = "Instrumental"
        bpm_stems = ["Instrumental"]
        _record_used("Instrumental")
    else:
        inst_parts: list[tuple[str, np.ndarray]] = []
        for orig_name, lower_name, _ in stem_entries:
            if _is_vocal_stem(lower_name):
                continue
            y = _get(orig_name)
            if y is not None and _rms(y) > 1e-4:
                inst_parts.append((orig_name, y))

        if inst_parts:
            y_rhythm = _align_and_mix([(y, 1.0) for _, y in inst_parts])
            bpm_source = "Instrumental"
            bpm_stems = [name for name, _ in inst_parts]
            for name in bpm_stems:
                _record_used(name)
            if y_harm is None:
                y_harm = y_rhythm
                suppress_percussion = True

    # 3. Fallback to original source audio if no instrumental/non-vocal stems were usable
    if y_harm is None or y_rhythm is None:
        src_path = fallback_path or (stem_entries[0][2] if stem_entries else None)
        if not src_path or not Path(src_path).exists():
            raise FileNotFoundError("No readable audio files provided for music analysis.")
        y_src = _load_mono(src_path, target_sr=ANALYSIS_SR, max_sec=MAX_ANALYSIS_SEC)
        if y_harm is None:
            y_harm = y_src
            suppress_percussion = True
        if y_rhythm is None:
            y_rhythm = y_src
            bpm_source = "Original"
            bpm_stems = ["Original"]
        if not used_stems:
            _record_used("Original")

    # 4. Run Key, BPM, and Time Signature analysis
    key_info, chroma_norm = _detect_key(
        y_harm=y_harm,
        y_bass=y_bass,
        sr=ANALYSIS_SR,
        hop_length=HOP_LENGTH,
        suppress_percussion=suppress_percussion,
    )
    oenv, o_low, o_mid, _ = _band_onset_envelopes(y_rhythm, sr=ANALYSIS_SR, hop_length=HOP_LENGTH)
    bpm, bpm_conf, beat_frames = _detect_bpm_and_beats(
        oenv=oenv,
        o_low=o_low,
        o_mid=o_mid,
        sr=ANALYSIS_SR,
        hop_length=HOP_LENGTH,
    )
    meter_info = _detect_time_signature(
        oenv=oenv,
        o_low=o_low,
        o_mid=o_mid,
        chroma_norm=chroma_norm,
        y_bass=y_bass,
        beat_frames=beat_frames,
        bpm=bpm,
        sr=ANALYSIS_SR,
        hop_length=HOP_LENGTH,
    )

    elapsed = round(time.perf_counter() - t0, 2)

    return {
        "key": key_info["key"],
        "key_short": key_info["key_short"],
        "root": key_info["root"],
        "mode": key_info["mode"],
        "camelot": key_info["camelot"],
        "alt_key": key_info.get("alt_key"),
        "alt_camelot": key_info.get("alt_camelot"),
        "key_confidence": key_info["key_confidence"],
        "tuning_hz": key_info["tuning_hz"],
        "bpm": bpm,
        "bpm_rounded": int(round(bpm)),
        "half_bpm": round(bpm / 2.0, 1),
        "double_bpm": round(bpm * 2.0, 1),
        "bpm_confidence": bpm_conf,
        "bpm_source": bpm_source,
        "bpm_stems": bpm_stems,
        "time_signature": meter_info["time_signature"],
        "beats_per_bar": meter_info["beats_per_bar"],
        "beat_unit": meter_info["beat_unit"],
        "time_sig_confidence": meter_info["time_sig_confidence"],
        "used_stems": used_stems,
        "elapsed_sec": elapsed,
    }
