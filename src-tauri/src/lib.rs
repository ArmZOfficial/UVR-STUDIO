mod audio;
mod onnx_bridge;
mod worker;

use audio::{AudioInfo, MixExportResult, MixStemInput, WaveformData};
use onnx_bridge::OnnxNativeStatus;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tauri::http::{header, Response, StatusCode};
use tauri::{AppHandle, State};
use worker::WorkerManager;

struct AppState {
    worker: Arc<WorkerManager>,
    project_root: PathBuf,
}

#[derive(Debug, Serialize)]
struct SystemStatus {
    worker: Value,
    onnx_cpp: OnnxNativeStatus,
    project_root: String,
    default_output_dir: String,
}

#[derive(Debug, Deserialize)]
struct SeparateRequest {
    input_path: String,
    model_filename: String,
    output_format: Option<String>,
    output_dir: Option<String>,
    single_stem: Option<String>,
}

/// Locate the UTWO UVR project root (works both during `cargo run` and when launched from target/release or root).
fn resolve_project_root() -> PathBuf {
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.to_path_buf());
            if let Some(p1) = dir.parent() {
                candidates.push(p1.to_path_buf());
                if let Some(p2) = p1.parent() {
                    candidates.push(p2.to_path_buf());
                    if let Some(p3) = p2.parent() {
                        candidates.push(p3.to_path_buf());
                    }
                }
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.clone());
        if let Some(p) = cwd.parent() {
            candidates.push(p.to_path_buf());
        }
    }
    candidates.push(PathBuf::from(r"E:\CandyCore\UTWO UVR"));

    for c in candidates {
        if c.join("worker").join("worker.py").exists() {
            return c;
        }
    }
    PathBuf::from(r"E:\CandyCore\UTWO UVR")
}

#[tauri::command]
async fn get_system_status(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<SystemStatus, String> {
    let worker_info = state.worker.request(&app, json!({ "cmd": "info" })).await?;
    let onnx_cpp = onnx_bridge::probe_onnx_cpp_backend(&state.project_root);
    let default_output_dir = state.project_root.join("output");
    let _ = std::fs::create_dir_all(&default_output_dir);

    Ok(SystemStatus {
        worker: worker_info,
        onnx_cpp,
        project_root: state.project_root.to_string_lossy().to_string(),
        default_output_dir: default_output_dir.to_string_lossy().to_string(),
    })
}

#[tauri::command]
async fn probe_audio_file(path: String) -> Result<AudioInfo, String> {
    tokio::task::spawn_blocking(move || audio::probe_audio(&path))
        .await
        .map_err(|e| format!("Task join error: {e}"))?
}

#[tauri::command]
async fn compute_waveform(path: String, bins: Option<usize>) -> Result<WaveformData, String> {
    let n = bins.unwrap_or(320);
    tokio::task::spawn_blocking(move || audio::compute_waveform(&path, n))
        .await
        .map_err(|e| format!("Task join error: {e}"))?
}

#[tauri::command]
async fn separate_track(
    app: AppHandle,
    state: State<'_, AppState>,
    req: SeparateRequest,
) -> Result<Value, String> {
    let input_path = Path::new(&req.input_path);
    let song_slug = input_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("track")
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '-' || c == '_' || c == ' ' {
                c
            } else {
                '_'
            }
        })
        .collect::<String>()
        .trim()
        .to_string();

    let base_out = req
        .output_dir
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| state.project_root.join("output"));

    let job_out = base_out.join(if song_slug.is_empty() {
        "track".to_string()
    } else {
        song_slug
    });

    std::fs::create_dir_all(&job_out)
        .map_err(|e| format!("Failed creating output folder: {e}"))?;

    state
        .worker
        .request(
            &app,
            json!({
                "cmd": "separate",
                "input_path": req.input_path,
                "output_dir": job_out.to_string_lossy(),
                "model_filename": req.model_filename,
                "output_format": req.output_format.unwrap_or_else(|| "WAV".to_string()),
                "single_stem": req.single_stem,
                "sample_rate": 44100
            }),
        )
        .await
}

#[tauri::command]
async fn warmup_model(
    app: AppHandle,
    state: State<'_, AppState>,
    model_filename: String,
) -> Result<Value, String> {
    let default_out = state.project_root.join("output");
    state
        .worker
        .request(
            &app,
            json!({
                "cmd": "warmup",
                "model_filename": model_filename,
                "output_dir": default_out.to_string_lossy()
            }),
        )
        .await
}

#[tauri::command]
async fn unload_vram(app: AppHandle, state: State<'_, AppState>) -> Result<Value, String> {
    state
        .worker
        .request(&app, json!({ "cmd": "unload" }))
        .await
}

#[tauri::command]
async fn export_custom_mix(
    stems: Vec<MixStemInput>,
    master_gain: f32,
    output_path: String,
) -> Result<MixExportResult, String> {
    tokio::task::spawn_blocking(move || audio::export_mix_wav(stems, master_gain, &output_path))
        .await
        .map_err(|e| format!("Mixdown task failed: {e}"))?
}

#[tauri::command]
fn open_in_explorer(path: String) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    {
        let p = Path::new(&path);
        if p.is_file() {
            std::process::Command::new("explorer")
                .args(["/select,", &path])
                .spawn()
                .map_err(|e| format!("Explorer error: {e}"))?;
        } else {
            std::process::Command::new("explorer")
                .arg(&path)
                .spawn()
                .map_err(|e| format!("Explorer error: {e}"))?;
        }
    }
    Ok(())
}

fn mime_for_audio(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("wav") => "audio/wav",
        Some("flac") => "audio/flac",
        Some("mp3") => "audio/mpeg",
        Some("ogg") => "audio/ogg",
        Some("m4a") | Some("aac") => "audio/mp4",
        _ => "application/octet-stream",
    }
}

pub fn run() {
    let project_root = resolve_project_root();
    let worker_mgr = Arc::new(WorkerManager::new(project_root.clone()));
    let worker_for_exit = Arc::clone(&worker_mgr);

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(AppState {
            worker: worker_mgr,
            project_root,
        })
        // High-speed local audio streaming protocol for Web Audio API mixer (`http://stem.localhost/audio?path=...`)
        .register_uri_scheme_protocol("stem", |_ctx, request| {
            let uri = request.uri().to_string();
            let raw_path = uri
                .split("path=")
                .nth(1)
                .map(|s| s.split('&').next().unwrap_or(s))
                .and_then(|enc| urlencoding::decode(enc).ok())
                .map(|c| c.into_owned());

            let Some(file_path) = raw_path else {
                return Response::builder()
                    .status(StatusCode::BAD_REQUEST)
                    .body(b"Missing path parameter".to_vec())
                    .unwrap();
            };

            let path = Path::new(&file_path);
            let bytes = match std::fs::read(path) {
                Ok(b) => b,
                Err(_) => {
                    return Response::builder()
                        .status(StatusCode::NOT_FOUND)
                        .body(b"Audio file not found".to_vec())
                        .unwrap();
                }
            };

            Response::builder()
                .status(StatusCode::OK)
                .header(header::CONTENT_TYPE, mime_for_audio(path))
                .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
                .header(header::CACHE_CONTROL, "no-store")
                .body(bytes)
                .unwrap()
        })
        .invoke_handler(tauri::generate_handler![
            get_system_status,
            probe_audio_file,
            compute_waveform,
            separate_track,
            warmup_model,
            unload_vram,
            export_custom_mix,
            open_in_explorer,
        ])
        .build(tauri::generate_context!())
        .expect("error while building UTWO UVR Studio");

    app.run(move |_app_handle, event| {
        if let tauri::RunEvent::Exit = event {
            tauri::async_runtime::block_on(async {
                worker_for_exit.shutdown().await;
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn test_onnx_cpp_ffi_bridge() {
        let root = PathBuf::from(r"E:\CandyCore\UTWO UVR");
        let status = onnx_bridge::probe_onnx_cpp_backend(&root);
        println!("ONNX C++ Bridge: {:?}", status);
        assert!(status.linked, "Expected onnxruntime.dll C++ FFI to link");
        assert!(status.version.is_some(), "Expected ORT version string");
        assert!(status.cuda_ep_dll_present, "Expected CUDA EP DLL present");
    }

    #[test]
    fn test_native_rust_audio_probe_waveform_and_mixdown() {
        let clip = r"C:\Users\ArmZ\.gemini\antigravity\brain\4692121c-3645-4b91-aa23-1fc3ac7cd8d8\scratch\test_clip.wav";
        if !Path::new(clip).exists() {
            return;
        }
        let info = audio::probe_audio(clip).expect("probe_audio failed");
        assert_eq!(info.sample_rate, 44100);
        assert_eq!(info.channels, 2);
        assert!(info.duration_sec > 3.5);

        let wave = audio::compute_waveform(clip, 256).expect("compute_waveform failed");
        assert_eq!(wave.peaks.len(), 256);
        assert!(wave.peaks.iter().any(|&p| p > 0.1));

        let out_mix = r"C:\Users\ArmZ\.gemini\antigravity\brain\4692121c-3645-4b91-aa23-1fc3ac7cd8d8\scratch\test_rust_mix.wav";
        let mix = audio::export_mix_wav(
            vec![
                MixStemInput {
                    path: clip.to_string(),
                    gain: 0.8,
                    muted: false,
                },
                MixStemInput {
                    path: clip.to_string(),
                    gain: 0.4,
                    muted: false,
                },
            ],
            1.0,
            out_mix,
        )
        .expect("export_mix_wav failed");
        assert!(mix.size_bytes > 500_000);
        assert!(mix.peak_db <= 0.1);
        println!("Rust 24-bit WAV mixdown OK: {:?}", mix);
    }
}
