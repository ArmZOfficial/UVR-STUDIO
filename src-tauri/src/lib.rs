mod audio;
mod onnx_bridge;
mod updater;
mod worker;

use audio::{AudioInfo, MixExportResult, MixStemInput, WaveformData};
use onnx_bridge::OnnxNativeStatus;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tauri::http::{header, Response, StatusCode};
use tauri::{AppHandle, State};
use updater::{DownloadUpdateRequest, ReadyUpdate, UpdateInfo, UpdaterState};
use worker::WorkerManager;

struct AppState {
    worker: Arc<WorkerManager>,
    project_root: PathBuf,
    active_job_dir: Arc<tokio::sync::Mutex<Option<PathBuf>>>,
    updater: Arc<UpdaterState>,
}

#[derive(Debug, Serialize)]
struct SystemStatus {
    worker: Value,
    onnx_cpp: OnnxNativeStatus,
    project_root: String,
    default_output_dir: String,
    app_version: String,
}

#[derive(Debug, Deserialize)]
struct SeparateRequest {
    input_path: String,
    model_filename: String,
    output_format: Option<String>,
    output_dir: Option<String>,
    single_stem: Option<String>,
    device_mode: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
struct AnalyzeStemInput {
    name: String,
    path: String,
}

/// Sync bundled worker scripts from the read-only macOS `.app/Contents/Resources/`
/// into the writable `~/Library/Application Support/UTWO UVR Studio/` directory.
#[cfg(target_os = "macos")]
fn sync_macos_bundle_resources(resources_dir: &Path, data_dir: &Path) {
    let dst_worker = data_dir.join("worker");
    let _ = std::fs::create_dir_all(&dst_worker);
    let _ = std::fs::create_dir_all(data_dir.join("models"));
    let _ = std::fs::create_dir_all(data_dir.join("output"));

    let copy_if_changed = |src: PathBuf, dst: PathBuf| {
        if !src.is_file() {
            return;
        }
        if let Ok(src_bytes) = std::fs::read(&src) {
            let same = std::fs::read(&dst)
                .map(|b| b == src_bytes)
                .unwrap_or(false);
            if !same {
                let _ = std::fs::write(&dst, &src_bytes);
            }
        }
    };

    let src_worker = resources_dir.join("worker");
    copy_if_changed(src_worker.join("worker.py"), dst_worker.join("worker.py"));
    copy_if_changed(
        src_worker.join("music_analysis.py"),
        dst_worker.join("music_analysis.py"),
    );
    copy_if_changed(
        src_worker.join("pyproject-macos.toml"),
        dst_worker.join("pyproject-macos.toml"),
    );
    copy_if_changed(
        src_worker.join("pyproject-macos.toml"),
        dst_worker.join("pyproject.toml"),
    );
    let dst_wheels = dst_worker.join("wheels");
    let _ = std::fs::create_dir_all(&dst_wheels);
    if let Ok(entries) = std::fs::read_dir(src_worker.join("wheels")) {
        for entry in entries.flatten() {
            copy_if_changed(entry.path(), dst_wheels.join(entry.file_name()));
        }
    }
    copy_if_changed(
        resources_dir.join("setup-macos.sh"),
        data_dir.join("setup-macos.sh"),
    );
}

/// Locate the UTWO UVR project root (works during `cargo run`, Windows installs, and macOS `.app` bundles).
fn resolve_project_root() -> PathBuf {
    let mut candidates = Vec::new();
    let mut exe_dir_fallback = None;
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            exe_dir_fallback = Some(dir.to_path_buf());

            #[cfg(target_os = "macos")]
            {
                if let Some(contents_dir) = dir.parent() {
                    let resources_dir = contents_dir.join("Resources");
                    if resources_dir.join("worker").join("worker.py").exists() {
                        let base = std::env::var_os("HOME")
                            .map(|h| {
                                PathBuf::from(h)
                                    .join("Library")
                                    .join("Application Support")
                                    .join("UTWO UVR Studio")
                            })
                            .unwrap_or_else(|| std::env::temp_dir().join("utwo-uvr-studio"));
                        sync_macos_bundle_resources(&resources_dir, &base);
                        return base;
                    }
                }
            }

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

    for c in candidates {
        if c.join("worker").join("worker.py").exists() {
            return c;
        }
    }
    exe_dir_fallback
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."))
}

fn resolve_default_output_dir(project_root: &Path) -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        if !project_root.join(".git").exists() {
            if let Some(home) = std::env::var_os("HOME") {
                return PathBuf::from(home).join("Music").join("UTWO UVR Studio");
            }
        }
    }
    project_root.join("output")
}

/// Sanitize an audio file stem into a safe Windows directory name while preserving
/// Unicode characters including Thai vowels and tone marks (combining marks).
fn sanitize_song_slug(stem: &str) -> String {
    let cleaned: String = stem
        .chars()
        .map(|c| {
            if c.is_control() || matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') {
                '_'
            } else {
                c
            }
        })
        .collect();

    // Trim spaces/dots (Windows forbids trailing dots or spaces in folder names) and cap length
    // so output folder + stem filename + atomic temp suffix never exceeds MAX_PATH (260 chars).
    let trimmed = cleaned.trim_matches(|c: char| c.is_whitespace() || c == '.');
    let mut slug: String = trimmed.chars().take(48).collect();
    slug = slug
        .trim_end_matches(|c: char| c.is_whitespace() || c == '.')
        .to_string();

    if slug.is_empty() {
        return "track".to_string();
    }

    let upper = slug.to_ascii_uppercase();
    let is_reserved = matches!(
        upper.as_str(),
        "CON"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
    );
    if is_reserved {
        format!("_{slug}")
    } else {
        slug
    }
}

#[tauri::command]
async fn get_system_status(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<SystemStatus, String> {
    let worker_info = state.worker.request(&app, json!({ "cmd": "info" })).await?;
    let onnx_cpp = onnx_bridge::probe_onnx_cpp_backend(&state.project_root);
    let default_output_dir = resolve_default_output_dir(&state.project_root);
    let _ = std::fs::create_dir_all(&default_output_dir);

    Ok(SystemStatus {
        worker: worker_info,
        onnx_cpp,
        project_root: state.project_root.to_string_lossy().to_string(),
        default_output_dir: default_output_dir.to_string_lossy().to_string(),
        app_version: updater::CURRENT_VERSION.to_string(),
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
    let song_slug = sanitize_song_slug(
        input_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("track"),
    );

    let base_out = req
        .output_dir
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| resolve_default_output_dir(&state.project_root));

    let job_out = base_out.join(song_slug);

    std::fs::create_dir_all(&job_out)
        .map_err(|e| format!("Failed creating output folder: {e}"))?;

    *state.active_job_dir.lock().await = Some(job_out.clone());
    let result = state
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
                "sample_rate": 44100,
                "device_mode": req.device_mode.unwrap_or_else(|| "auto".to_string())
            }),
        )
        .await;
    *state.active_job_dir.lock().await = None;
    result
}

#[tauri::command]
async fn cancel_separation(state: State<'_, AppState>) -> Result<Value, String> {
    state.worker.cancel().await;

    // Best-effort cleanup of temp chain/karaoke dirs & interrupted .part model downloads
    if let Some(job_dir) = state.active_job_dir.lock().await.take() {
        if let Ok(entries) = std::fs::read_dir(&job_dir) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if name.starts_with(".utwo_chain_") || name.starts_with(".utwo_kara_") {
                    let _ = std::fs::remove_dir_all(entry.path());
                } else if name.starts_with('.') && entry.path().is_file() {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
        }
    }
    let models_dir = state.project_root.join("models");
    if let Ok(entries) = std::fs::read_dir(&models_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.ends_with(".part") && entry.path().is_file() {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }

    Ok(json!({ "cancelled": true }))
}

#[tauri::command]
async fn analyze_music(
    app: AppHandle,
    state: State<'_, AppState>,
    stems: Vec<AnalyzeStemInput>,
    fallback_path: Option<String>,
) -> Result<Value, String> {
    state
        .worker
        .request(
            &app,
            json!({
                "cmd": "analyze",
                "stems": stems,
                "fallback_path": fallback_path
            }),
        )
        .await
}

#[tauri::command]
async fn warmup_model(
    app: AppHandle,
    state: State<'_, AppState>,
    model_filename: String,
    device_mode: Option<String>,
) -> Result<Value, String> {
    let default_out = resolve_default_output_dir(&state.project_root);
    state
        .worker
        .request(
            &app,
            json!({
                "cmd": "warmup",
                "model_filename": model_filename,
                "output_dir": default_out.to_string_lossy(),
                "device_mode": device_mode.unwrap_or_else(|| "auto".to_string())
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
async fn read_audio_bytes(path: String) -> Result<tauri::ipc::Response, String> {
    let bytes = tokio::task::spawn_blocking(move || {
        std::fs::read(&path).map_err(|e| format!("Cannot read audio file: {e}"))
    })
    .await
    .map_err(|e| format!("Audio read task failed: {e}"))??;
    Ok(tauri::ipc::Response::new(bytes))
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
fn get_app_version() -> String {
    updater::CURRENT_VERSION.to_string()
}

#[tauri::command]
async fn check_for_update(state: State<'_, AppState>) -> Result<UpdateInfo, String> {
    updater::check_for_update(&state.project_root, &state.updater).await
}

#[tauri::command]
async fn download_update(
    app: AppHandle,
    state: State<'_, AppState>,
    req: DownloadUpdateRequest,
) -> Result<ReadyUpdate, String> {
    updater::download_update(&app, &state.updater, req).await
}

#[tauri::command]
async fn install_update_and_restart(
    app: AppHandle,
    state: State<'_, AppState>,
    lang: Option<String>,
) -> Result<(), String> {
    updater::install_update_and_restart(&app, &state.project_root, &state.worker, &state.updater, lang)
        .await
}

#[tauri::command]
fn open_in_explorer(path: String) -> Result<(), String> {
    #[cfg(target_os = "windows")]
    {
        let normalized = path
            .strip_prefix(r"\\?\")
            .unwrap_or(&path)
            .replace('/', "\\");
        let p = Path::new(&normalized);
        if p.is_file() {
            std::process::Command::new("explorer")
                .args(["/select,", &normalized])
                .spawn()
                .map_err(|e| format!("Explorer error: {e}"))?;
        } else {
            std::process::Command::new("explorer")
                .arg(&normalized)
                .spawn()
                .map_err(|e| format!("Explorer error: {e}"))?;
        }
    }
    #[cfg(target_os = "macos")]
    {
        let p = Path::new(&path);
        let mut cmd = std::process::Command::new("open");
        if p.is_file() {
            cmd.arg("-R").arg(p);
        } else {
            cmd.arg(p);
        }
        cmd.spawn().map_err(|e| format!("Finder error: {e}"))?;
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        let p = Path::new(&path);
        let target = if p.is_file() {
            p.parent().unwrap_or(p)
        } else {
            p
        };
        std::process::Command::new("xdg-open")
            .arg(target)
            .spawn()
            .map_err(|e| format!("File manager error: {e}"))?;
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
            active_job_dir: Arc::new(tokio::sync::Mutex::new(None)),
            updater: Arc::new(UpdaterState::new()),
        })
        // High-speed local audio streaming protocol for Web Audio API mixer (`http://stem.localhost/audio?path=...`)
        .register_uri_scheme_protocol("stem", |_ctx, request| {
            let uri = request.uri().to_string();
            let raw_path = uri
                .split_once('?')
                .and_then(|(_, q)| {
                    q.split('&').find_map(|pair| pair.strip_prefix("path="))
                })
                .and_then(|enc| urlencoding::decode(enc).ok())
                .map(|c| c.into_owned());

            let Some(file_path) = raw_path else {
                return Response::builder()
                    .status(StatusCode::BAD_REQUEST)
                    .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
                    .body(b"Missing path parameter".to_vec())
                    .unwrap();
            };

            let path = Path::new(&file_path);
            let bytes = match std::fs::read(path) {
                Ok(b) => b,
                Err(_) => {
                    return Response::builder()
                        .status(StatusCode::NOT_FOUND)
                        .header(header::ACCESS_CONTROL_ALLOW_ORIGIN, "*")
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
            cancel_separation,
            analyze_music,
            warmup_model,
            unload_vram,
            read_audio_bytes,
            export_custom_mix,
            open_in_explorer,
            get_app_version,
            check_for_update,
            download_update,
            install_update_and_restart,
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
    fn test_sanitize_song_slug_preserves_thai_and_caps_length() {
        assert_eq!(sanitize_song_slug("เพลงรักนี้ที่บ้าน"), "เพลงรักนี้ที่บ้าน");
        assert_eq!(sanitize_song_slug("a:b/c*d?e"), "a_b_c_d_e");
        assert_eq!(sanitize_song_slug("CON"), "_CON");
        assert_eq!(sanitize_song_slug("..."), "track");
        assert_eq!(sanitize_song_slug("song... "), "song");
        let long = "ก".repeat(100);
        assert_eq!(sanitize_song_slug(&long).chars().count(), 48);
    }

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
