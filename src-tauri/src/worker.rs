use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;
use std::sync::Arc;
use tauri::{AppHandle, Emitter};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{oneshot, Mutex};

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

const CRASH_PREFIX: &str = "CUDA worker terminated unexpectedly";
pub const CANCELLED_ERR: &str = "Separation cancelled";
const STDERR_TAIL_LINES: usize = 80;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgressEvent {
    pub id: u64,
    pub stage: String,
    pub percent: Option<f64>,
    pub message: String,
}

pub struct WorkerManager {
    project_root: PathBuf,
    start_lock: Mutex<()>,
    stdin: Arc<Mutex<Option<ChildStdin>>>,
    child: Arc<Mutex<Option<Child>>>,
    pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, String>>>>>,
    next_id: AtomicU64,
    /// After a native crash the worker restarts with UTWO_SAFE_GPU=1 (FP32, no cuDNN tuning).
    safe_gpu: AtomicBool,
    /// Set when the user explicitly clicks Cancel so worker termination is not treated as a crash.
    cancelling: Arc<AtomicBool>,
}

impl WorkerManager {
    pub fn new(project_root: PathBuf) -> Self {
        Self {
            project_root,
            start_lock: Mutex::new(()),
            stdin: Arc::new(Mutex::new(None)),
            child: Arc::new(Mutex::new(None)),
            pending: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
            safe_gpu: AtomicBool::new(false),
            cancelling: Arc::new(AtomicBool::new(false)),
        }
    }

    pub async fn ensure_started(&self, app: &AppHandle) -> Result<(), String> {
        let _start_guard = self.start_lock.lock().await;
        {
            let mut guard = self.child.lock().await;
            if let Some(child) = guard.as_mut() {
                if let Ok(None) = child.try_wait() {
                    return Ok(());
                }
            }
        }

        let venv_dir = self.project_root.join("worker").join(".venv");
        let worker_script = self.project_root.join("worker").join("worker.py");
        if !worker_script.exists() {
            return Err(format!(
                "Worker script missing at {}",
                worker_script.display()
            ));
        }

        #[cfg(not(target_os = "windows"))]
        {
            self.ensure_unix_venv(app, &venv_dir).await?;
        }

        let resolved_py = resolve_worker_python(&venv_dir)?;

        let mut cmd = Command::new(&resolved_py.executable);
        cmd.arg("-u")
            .arg(&worker_script)
            .current_dir(self.project_root.join("worker"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .env("PYTHONFAULTHANDLER", "1")
            // UTF-8 everywhere (pipes, open(), subprocess) regardless of OS locale
            .env("PYTHONUTF8", "1")
            .env("PYTHONIOENCODING", "utf-8:backslashreplace")
            .env("PYTHONNOUSERSITE", "1")
            .env("VIRTUAL_ENV", &venv_dir)
            .env_remove("PYTHONHOME")
            .kill_on_drop(true);
        #[cfg(target_os = "macos")]
        {
            cmd.env("PYTORCH_ENABLE_MPS_FALLBACK", "1");
        }
        if let Some(site_pkgs) = &resolved_py.pythonpath {
            cmd.env("PYTHONPATH", site_pkgs);
        } else {
            cmd.env_remove("PYTHONPATH");
        }
        if self.safe_gpu.load(Ordering::SeqCst) {
            cmd.env("UTWO_SAFE_GPU", "1");
        }

        #[cfg(target_os = "windows")]
        {
            cmd.creation_flags(CREATE_NO_WINDOW);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Failed to spawn CUDA worker: {e}"))?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "Failed to attach worker stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "Failed to attach worker stdout".to_string())?;
        let stderr = child
            .stderr
            .take()
            .ok_or_else(|| "Failed to attach worker stderr".to_string())?;

        *self.stdin.lock().await = Some(stdin);
        *self.child.lock().await = Some(child);

        let (ready_tx, ready_rx) = oneshot::channel::<Result<(), String>>();
        let ready_tx = Arc::new(Mutex::new(Some(ready_tx)));

        // Stderr reader task: forward diagnostics and keep the tail for crash reports
        let tail: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
        let tail_err = Arc::clone(&tail);
        let app_err = app.clone();
        let stderr_task = tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if line.trim().is_empty() {
                    continue;
                }
                {
                    let mut t = tail_err.lock().await;
                    if t.len() == STDERR_TAIL_LINES {
                        t.pop_front();
                    }
                    t.push_back(line.clone());
                }
                let _ = app_err.emit("worker-log", line);
            }
        });

        // Clear any leftover cancelling flag before spawning a fresh worker
        self.cancelling.store(false, Ordering::SeqCst);

        // Stdout reader task (JSON-lines protocol)
        let child_arc = Arc::clone(&self.child);
        let crash_log = self.project_root.join("worker-crash.log");
        let pending_clone = Arc::clone(&self.pending);
        let cancelling_out = Arc::clone(&self.cancelling);
        let app_clone = app.clone();
        let ready_tx_out = Arc::clone(&ready_tx);
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let parsed: Value = match serde_json::from_str(&line) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let msg_type = parsed.get("type").and_then(|v| v.as_str()).unwrap_or("");

                match msg_type {
                    "ready" => {
                        if let Some(tx) = ready_tx_out.lock().await.take() {
                            let _ = tx.send(Ok(()));
                        }
                    }
                    "progress" => {
                        let ev = ProgressEvent {
                            id: parsed.get("id").and_then(|v| v.as_u64()).unwrap_or(0),
                            stage: parsed
                                .get("stage")
                                .and_then(|v| v.as_str())
                                .unwrap_or("separating")
                                .to_string(),
                            percent: parsed.get("percent").and_then(|v| v.as_f64()),
                            message: parsed
                                .get("message")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string(),
                        };
                        let _ = app_clone.emit("separation-progress", ev);
                    }
                    "result" => {
                        let id = parsed.get("id").and_then(|v| v.as_u64()).unwrap_or(0);
                        let ok = parsed.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                        let res = if ok {
                            Ok(parsed.get("data").cloned().unwrap_or(Value::Null))
                        } else {
                            Err(parsed
                                .get("error")
                                .and_then(|v| v.as_str())
                                .unwrap_or("Worker error")
                                .to_string())
                        };
                        if let Some(tx) = pending_clone.lock().await.remove(&id) {
                            let _ = tx.send(res);
                        }
                    }
                    _ => {}
                }
            }

            // Worker closed — if cancelled by user, exit quietly without writing a crash log
            if cancelling_out.swap(false, Ordering::SeqCst) {
                if let Some(tx) = ready_tx_out.lock().await.take() {
                    let _ = tx.send(Err(CANCELLED_ERR.to_string()));
                }
                let mut map = pending_clone.lock().await;
                for (_, tx) in map.drain() {
                    let _ = tx.send(Err(CANCELLED_ERR.to_string()));
                }
                return;
            }

            // Worker closed unexpectedly — collect why, then fail any pending calls
            let _ = tokio::time::timeout(Duration::from_secs(3), stderr_task).await;
            let exit_code = {
                let mut guard = child_arc.lock().await;
                match guard.as_mut() {
                    Some(c) => tokio::time::timeout(Duration::from_secs(3), c.wait())
                        .await
                        .ok()
                        .and_then(|r| r.ok())
                        .and_then(|s| s.code()),
                    None => None,
                }
            };
            let tail: Vec<String> = tail.lock().await.iter().cloned().collect();
            let detail = crash_detail(exit_code, &tail, &crash_log);

            if let Some(tx) = ready_tx_out.lock().await.take() {
                let _ = tx.send(Err(format!("Worker exited before signaling ready ({detail})")));
            }
            let mut map = pending_clone.lock().await;
            for (_, tx) in map.drain() {
                let _ = tx.send(Err(format!("{CRASH_PREFIX} ({detail})")));
            }
        });

        match tokio::time::timeout(std::time::Duration::from_secs(90), ready_rx).await {
            Ok(Ok(Ok(()))) => Ok(()),
            Ok(Ok(Err(e))) => {
                self.shutdown().await;
                Err(e)
            }
            Ok(Err(_)) => {
                self.shutdown().await;
                Err("Worker handshake channel closed".to_string())
            }
            Err(_) => {
                self.shutdown().await;
                Err("Timed out waiting for AI worker startup (90s)".to_string())
            }
        }
    }

    /// Sends a request; if the worker dies natively during separation/warmup, restarts it once
    /// in safe GPU mode (FP32, PyTorch defaults) and retries. On Unix/macOS, if the worker
    /// reports a missing core Python module (e.g. from an interrupted first-launch venv setup),
    /// shuts down the broken worker, clears its stamp, and automatically repairs & retries once.
    pub async fn request(&self, app: &AppHandle, payload: Value) -> Result<Value, String> {
        let cmd = payload.get("cmd").and_then(|v| v.as_str()).unwrap_or("").to_string();
        match self.request_once(app, payload.clone()).await {
            Err(e)
                if e.starts_with(CRASH_PREFIX)
                    && matches!(cmd.as_str(), "separate" | "warmup")
                    && !self.safe_gpu.swap(true, Ordering::SeqCst) =>
            {
                let _ = app.emit(
                    "worker-log",
                    format!("[host] {e}; restarting worker in safe GPU mode and retrying"),
                );
                self.request_once(app, payload).await
            }
            #[cfg(target_os = "windows")]
            Err(e) if is_missing_core_module_error(&e) => {
                self.shutdown().await;
                Err(format!(
                    "{e} — AI engine is incomplete. Open \"UVR Studio - Set up AI engine\" from the Start menu or run setup.bat."
                ))
            }
            #[cfg(not(target_os = "windows"))]
            Err(e) if is_missing_core_module_error(&e) => {
                let _ = app.emit(
                    "worker-log",
                    format!("[host] Detected incomplete Python runtime ({e}); repairing AI engine…"),
                );
                self.shutdown().await;
                let stamp = self
                    .project_root
                    .join("worker")
                    .join(".venv")
                    .join(".utwo-pyproject-stamp");
                let _ = std::fs::remove_file(&stamp);
                self.request_once(app, payload).await
            }
            other => other,
        }
    }

    async fn request_once(&self, app: &AppHandle, mut payload: Value) -> Result<Value, String> {
        self.ensure_started(app).await?;

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("id".to_string(), json!(id));
        }

        let (tx, rx) = oneshot::channel();
        self.pending.lock().await.insert(id, tx);

        let serialized = format!("{}\n", payload);
        {
            let mut guard = self.stdin.lock().await;
            let stdin = guard
                .as_mut()
                .ok_or_else(|| "CUDA worker stdin not connected".to_string())?;
            stdin
                .write_all(serialized.as_bytes())
                .await
                .map_err(|e| format!("Failed writing to worker: {e}"))?;
            stdin
                .flush()
                .await
                .map_err(|e| format!("Failed flushing worker stdin: {e}"))?;
        }

        rx.await
            .map_err(|_| "Worker dropped response channel".to_string())?
    }

    /// Immediately cancels any running separation/download by terminating the worker cleanly
    /// without logging a crash or triggering safe-GPU retry.
    pub async fn cancel(&self) {
        self.cancelling.store(true, Ordering::SeqCst);
        {
            let mut map = self.pending.lock().await;
            for (_, tx) in map.drain() {
                let _ = tx.send(Err(CANCELLED_ERR.to_string()));
            }
        }
        if let Some(mut child) = self.child.lock().await.take() {
            let _ = child.kill().await;
            let _ = tokio::time::timeout(Duration::from_secs(2), child.wait()).await;
        }
        *self.stdin.lock().await = None;
    }

    #[cfg(not(target_os = "windows"))]
    async fn ensure_unix_venv(&self, app: &AppHandle, venv_dir: &Path) -> Result<(), String> {
        let worker_dir = self.project_root.join("worker");
        let pyproject_path = worker_dir.join("pyproject.toml");
        let stamp_path = venv_dir.join(".utwo-pyproject-stamp");
        let desired_stamp = std::fs::read_to_string(&pyproject_path).unwrap_or_default();

        let py_exists = venv_dir.join("bin").join("python").is_file()
            || venv_dir.join("bin").join("python3").is_file();
        let core_installed = py_exists && unix_venv_has_core_packages(venv_dir);

        if core_installed {
            if desired_stamp.is_empty() {
                return Ok(());
            }
            if let Ok(existing) = std::fs::read_to_string(&stamp_path) {
                if existing == desired_stamp {
                    return Ok(());
                }
            } else if verify_unix_venv_imports(venv_dir).await.is_ok() {
                // Existing healthy manual venv (e.g. from setup-macos.sh): record stamp and reuse
                let _ = std::fs::write(&stamp_path, &desired_stamp);
                return Ok(());
            }
        }

        let repairing = py_exists && !core_installed;
        let start_msg = if repairing {
            "Repairing incomplete AI engine…"
        } else {
            "Installing AI engine (first launch, 1–3 min)…"
        };
        let _ = app.emit(
            "setup-status",
            json!({
                "active": true,
                "stage": if repairing { "repairing" } else { "installing" },
                "message": start_msg
            }),
        );
        let _ = app.emit("worker-log", format!("[host] {start_msg}"));

        // If an earlier uv sync was interrupted after creating an empty .venv/bin/python
        // (or left a stale lockfile from another macOS/arch), clean it so uv sync rebuilds cleanly.
        if repairing {
            let _ = std::fs::remove_dir_all(venv_dir);
            let _ = std::fs::remove_file(worker_dir.join("uv.lock"));
        } else if !desired_stamp.is_empty() {
            let existing = std::fs::read_to_string(&stamp_path).unwrap_or_default();
            if existing != desired_stamp {
                let _ = std::fs::remove_file(worker_dir.join("uv.lock"));
            }
        }

        let uv_bin = find_or_install_uv(app, &self.project_root).await.inspect_err(|_| {
            let _ = app.emit("setup-status", json!({ "active": false }));
        })?;

        let mut cmd = Command::new(&uv_bin);
        cmd.arg("sync")
            .arg("--directory")
            .arg(&worker_dir)
            .arg("--python")
            .arg("3.11")
            .arg("--managed-python")
            .arg("--no-progress")
            .env("PYTHONUTF8", "1")
            .env("UV_LINK_MODE", "copy")
            .env("UV_NO_PROGRESS", "1")
            .env("UV_NATIVE_TLS", "true")
            .env_remove("VIRTUAL_ENV")
            .env_remove("PYTHONHOME")
            .env_remove("PYTHONPATH")
            .env_remove("UV_PROJECT_ENVIRONMENT")
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().map_err(|e| {
            let _ = app.emit("setup-status", json!({ "active": false }));
            format!("Failed to start uv AI engine setup: {e}")
        })?;

        let stderr = child.stderr.take();
        let app_err = app.clone();
        let tail: Arc<Mutex<VecDeque<String>>> = Arc::new(Mutex::new(VecDeque::new()));
        let tail_clone = Arc::clone(&tail);
        let stderr_reader = tokio::spawn(async move {
            if let Some(err) = stderr {
                let mut lines = BufReader::new(err).lines();
                while let Ok(Some(line)) = lines.next_line().await {
                    let trimmed = line.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    {
                        let mut t = tail_clone.lock().await;
                        if t.len() == 40 {
                            t.pop_front();
                        }
                        t.push_back(trimmed.to_string());
                    }
                    let _ = app_err.emit("worker-log", format!("[setup] {trimmed}"));
                    let _ = app_err.emit(
                        "setup-status",
                        json!({
                            "active": true,
                            "stage": "installing",
                            "message": trimmed
                        }),
                    );
                }
            }
        });

        let wait_res = tokio::time::timeout(Duration::from_secs(900), child.wait()).await;
        let _ = stderr_reader.await;

        let status = match wait_res {
            Ok(Ok(s)) => s,
            Ok(Err(e)) => {
                let _ = app.emit("setup-status", json!({ "active": false }));
                return Err(format!("AI engine setup process error: {e}"));
            }
            Err(_) => {
                let _ = child.kill().await;
                let _ = app.emit("setup-status", json!({ "active": false }));
                return Err("Timed out setting up Python AI engine (15 min)".to_string());
            }
        };

        if !status.success() {
            let _ = app.emit("setup-status", json!({ "active": false }));
            let last_lines: Vec<String> = tail.lock().await.iter().cloned().collect();
            let detail = setup_error_detail(&last_lines)
                .unwrap_or_else(|| format!("exit {:?}", status.code()));
            return Err(format!(
                "Automatic AI engine setup failed ({detail}). Check your internet connection or run setup-macos.sh."
            ));
        }

        let _ = app.emit(
            "setup-status",
            json!({
                "active": true,
                "stage": "verifying",
                "message": "Verifying PyTorch & audio-separator…"
            }),
        );

        if let Err(verify_err) = verify_unix_venv_imports(venv_dir).await {
            let _ = app.emit("setup-status", json!({ "active": false }));
            return Err(format!(
                "AI engine verification failed after setup ({verify_err}). Please check your internet connection and retry, or run setup-macos.sh."
            ));
        }

        if !desired_stamp.is_empty() {
            let _ = std::fs::write(&stamp_path, &desired_stamp);
        }
        let _ = app.emit("setup-status", json!({ "active": false }));
        let _ = app.emit("worker-log", "[host] Python AI engine setup complete.");
        Ok(())
    }

    pub async fn shutdown(&self) {
        self.cancelling.store(true, Ordering::SeqCst);
        if let Some(mut child) = self.child.lock().await.take() {
            let _ = child.kill().await;
        }
        *self.stdin.lock().await = None;
    }
}

/// uv prints the real error first and generic `hint:` lines last; report the error.
#[cfg(any(not(target_os = "windows"), test))]
fn setup_error_detail(lines: &[String]) -> Option<String> {
    let start = lines
        .iter()
        .position(|l| l.starts_with("error:") || l.starts_with('×'))
        .unwrap_or(lines.len().saturating_sub(3));
    let detail: Vec<&str> = lines[start..]
        .iter()
        .map(String::as_str)
        .filter(|l| !l.starts_with("hint:"))
        .collect();
    if detail.is_empty() {
        return lines.last().cloned();
    }
    Some(detail.join(" ").chars().take(300).collect())
}

/// One-line summary of a worker crash for the UI; the full stderr tail goes to worker-crash.log.
fn crash_detail(exit_code: Option<i32>, tail: &[String], log_path: &Path) -> String {
    let code = match exit_code {
        Some(c) => {
            let u = c as u32;
            let name = match u {
                0xC000_0005 => " access violation",
                0xC000_0409 => " fail-fast / stack buffer overrun",
                0xC000_0374 => " heap corruption",
                0xC000_00FD => " stack overflow",
                0xC000_001D => " illegal instruction",
                0xC000_0017 | 0xC000_012D => " out of memory",
                3 => " abort()",
                _ => "",
            };
            if u >= 0xC000_0000 {
                format!("exit 0x{u:08X}{name}")
            } else {
                format!("exit {c}{name}")
            }
        }
        None => "no exit code".to_string(),
    };

    // Most telling line: a fatal/exception marker, else the last line printed.
    let key = tail
        .iter()
        .rev()
        .find(|l| {
            let l = l.to_ascii_lowercase();
            l.contains("fatal") || l.contains("error") || l.contains("exception")
        })
        .or_else(|| tail.last())
        .map(|l| {
            let l = l.trim();
            if l.chars().count() > 160 {
                format!("{}…", l.chars().take(160).collect::<String>())
            } else {
                l.to_string()
            }
        });

    let log_content = format!("{code}\n\n{}\n", tail.join("\n"));
    let written_path = if std::fs::write(log_path, &log_content).is_ok() {
        Some(log_path.to_path_buf())
    } else {
        let fallback = std::env::temp_dir().join("utwo-uvr-worker-crash.log");
        std::fs::write(&fallback, &log_content).ok().map(|_| fallback)
    };

    let joined_lower = tail.join("\n").to_ascii_lowercase();
    let missing_vcredist = joined_lower.contains("winerror 126")
        || joined_lower.contains("fbgemm.dll")
        || joined_lower.contains("vcruntime")
        || joined_lower.contains("msvcp140");

    let mut out = code;
    if let Some(k) = key {
        out.push_str(": ");
        out.push_str(&k);
    }
    if missing_vcredist {
        out.push_str(" (install Microsoft Visual C++ 2015-2022 Redistributable x64)");
    }
    if let Some(lp) = written_path {
        out.push_str(&format!(" — log: {}", lp.display()));
    }
    out
}

struct ResolvedPython {
    executable: PathBuf,
    pythonpath: Option<PathBuf>,
}

/// Resolve the worker Python executable, automatically falling back to a matching
/// uv-managed CPython install if `worker/.venv` was created under a different Windows user profile
/// (where uv's hardcoded trampoline path no longer exists).
#[cfg(target_os = "windows")]
fn resolve_worker_python(venv_dir: &Path) -> Result<ResolvedPython, String> {
    let venv_py = venv_dir.join("Scripts").join("python.exe");
    let site_pkgs = venv_dir.join("Lib").join("site-packages");
    let cfg_path = venv_dir.join("pyvenv.cfg");

    let cfg_text = std::fs::read_to_string(&cfg_path).unwrap_or_default();
    let cfg_home = cfg_text.lines().find_map(|l| {
        let (k, v) = l.split_once('=')?;
        if k.trim().eq_ignore_ascii_case("home") {
            Some(PathBuf::from(v.trim()))
        } else {
            None
        }
    });
    let cfg_ver = cfg_text.lines().find_map(|l| {
        let (k, v) = l.split_once('=')?;
        if k.trim().eq_ignore_ascii_case("version_info") {
            Some(v.trim().to_string())
        } else {
            None
        }
    });

    // Normal case: venv python exists AND its base `home\python.exe` exists.
    if venv_py.is_file() {
        let home_ok = cfg_home
            .as_ref()
            .map(|h| h.join("python.exe").is_file())
            .unwrap_or(true);
        if home_ok {
            return Ok(ResolvedPython {
                executable: venv_py,
                pythonpath: None,
            });
        }
    }

    // Relocated / cross-profile venv fallback: locate matching uv-managed CPython in %APPDATA%\uv\python
    if site_pkgs.is_dir() {
        if let Some(base_home) = find_uv_python_home(cfg_ver.as_deref()) {
            let base_py = base_home.join("python.exe");
            // Best-effort repair of pyvenv.cfg & standard venvlauncher so CLI tools work too
            if cfg_path.is_file() && !cfg_text.is_empty() {
                let repaired: String = cfg_text
                    .lines()
                    .map(|l| {
                        if l.split_once('=')
                            .map(|(k, _)| k.trim().eq_ignore_ascii_case("home"))
                            .unwrap_or(false)
                        {
                            format!("home = {}", base_home.display())
                        } else {
                            l.to_string()
                        }
                    })
                    .collect::<Vec<_>>()
                    .join("\r\n");
                let _ = std::fs::write(&cfg_path, repaired);
                let launcher = base_home.join("Lib").join("venv").join("scripts").join("nt").join("python.exe");
                if launcher.is_file() && std::fs::copy(&launcher, &venv_py).is_ok() {
                    return Ok(ResolvedPython {
                        executable: venv_py,
                        pythonpath: None,
                    });
                }
            }
            return Ok(ResolvedPython {
                executable: base_py,
                pythonpath: Some(site_pkgs),
            });
        }
    }

    if venv_py.is_file() {
        return Ok(ResolvedPython {
            executable: venv_py,
            pythonpath: None,
        });
    }

    Err(format!(
        "AI engine not installed yet (missing {}). Open \"UVR Studio - Set up AI engine\" from the Start menu or run setup.bat.",
        venv_py.display()
    ))
}

#[cfg(target_os = "windows")]
fn find_uv_python_home(version_hint: Option<&str>) -> Option<PathBuf> {
    let appdata = std::env::var_os("APPDATA")?;
    let uv_py_dir = PathBuf::from(appdata).join("uv").join("python");
    let entries = std::fs::read_dir(&uv_py_dir).ok()?;

    let major_minor = version_hint
        .and_then(|v| {
            let mut parts = v.split('.');
            Some(format!("{}.{}", parts.next()?, parts.next()?))
        })
        .unwrap_or_else(|| "3.11".to_string());

    let mut fallback: Option<PathBuf> = None;
    for entry in entries.flatten() {
        let p = entry.path();
        if !p.is_dir() || !p.join("python.exe").is_file() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().to_ascii_lowercase();
        if name.starts_with(&format!("cpython-{major_minor}")) {
            return Some(p);
        }
        if fallback.is_none() && name.starts_with("cpython-3.1") {
            fallback = Some(p);
        }
    }
    fallback
}

fn is_missing_core_module_error(err: &str) -> bool {
    err.contains("No module named 'torch'")
        || err.contains("No module named 'audio_separator'")
        || err.contains("No module named 'soundfile'")
        || err.contains("No module named 'imageio_ffmpeg'")
        || err.contains("No module named 'onnxruntime'")
}

#[cfg(not(target_os = "windows"))]
fn unix_venv_has_core_packages(venv_dir: &Path) -> bool {
    let lib_root = venv_dir.join("lib");
    let Ok(entries) = std::fs::read_dir(&lib_root) else {
        return false;
    };
    for entry in entries.flatten() {
        let sp = entry.path().join("site-packages");
        if sp.join("torch").join("__init__.py").is_file()
            && sp.join("audio_separator").join("__init__.py").is_file()
            && (sp.join("soundfile.py").is_file() || sp.join("soundfile").is_dir())
            && sp.join("imageio_ffmpeg").join("__init__.py").is_file()
        {
            return true;
        }
    }
    false
}

#[cfg(not(target_os = "windows"))]
async fn verify_unix_venv_imports(venv_dir: &Path) -> Result<(), String> {
    let py = if venv_dir.join("bin").join("python").is_file() {
        venv_dir.join("bin").join("python")
    } else {
        venv_dir.join("bin").join("python3")
    };
    if !py.is_file() {
        return Err(format!("missing {}", py.display()));
    }
    let output = tokio::time::timeout(
        Duration::from_secs(60),
        Command::new(&py)
            .args([
                "-c",
                "import torch, audio_separator, soundfile, imageio_ffmpeg",
            ])
            .env("PYTHONUTF8", "1")
            .env("PYTHONNOUSERSITE", "1")
            .env("VIRTUAL_ENV", venv_dir)
            .env_remove("PYTHONHOME")
            .env_remove("PYTHONPATH")
            .output(),
    )
    .await
    .map_err(|_| "import verification timed out".to_string())?
    .map_err(|e| format!("failed spawning verification python: {e}"))?;

    if output.status.success() {
        Ok(())
    } else {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let line = stderr
            .lines()
            .rev()
            .find(|l| !l.trim().is_empty())
            .unwrap_or("unknown import error")
            .trim();
        Err(line.to_string())
    }
}

#[cfg(not(target_os = "windows"))]
fn resolve_worker_python(venv_dir: &Path) -> Result<ResolvedPython, String> {
    let candidates = [
        venv_dir.join("bin").join("python"),
        venv_dir.join("bin").join("python3"),
    ];
    for py in candidates {
        if py.is_file() {
            return Ok(ResolvedPython {
                executable: py,
                pythonpath: None,
            });
        }
    }
    Err(format!(
        "AI engine not installed yet (missing {}). Please ensure you have an internet connection and relaunch, or run setup-macos.sh.",
        venv_dir.join("bin").join("python").display()
    ))
}

#[cfg(not(target_os = "windows"))]
async fn find_or_install_uv(app: &AppHandle, project_root: &Path) -> Result<PathBuf, String> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(contents) = exe.parent().and_then(|d| d.parent()) {
            candidates.push(contents.join("Resources").join("tools").join("uv"));
        }
    }
    candidates.push(project_root.join("tools").join("uv"));
    if let Some(home) = std::env::var_os("HOME") {
        let h = PathBuf::from(home);
        candidates.push(h.join(".local").join("bin").join("uv"));
        candidates.push(h.join(".cargo").join("bin").join("uv"));
    }
    candidates.push(PathBuf::from("/opt/homebrew/bin/uv"));
    candidates.push(PathBuf::from("/usr/local/bin/uv"));

    for c in &candidates {
        if c.is_file() {
            return Ok(c.clone());
        }
    }

    if let Ok(out) = Command::new("which").arg("uv").output().await {
        if out.status.success() {
            let found = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !found.is_empty() && Path::new(&found).is_file() {
                return Ok(PathBuf::from(found));
            }
        }
    }

    let _ = app.emit("worker-log", "[setup] Installing uv package manager…");
    let status = Command::new("sh")
        .args(["-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
        .status()
        .await
        .map_err(|e| format!("Failed installing uv: {e}"))?;
    if !status.success() {
        return Err("Failed to install uv package manager. Check your internet connection.".to_string());
    }

    if let Some(home) = std::env::var_os("HOME") {
        let h = PathBuf::from(home);
        for p in [
            h.join(".local").join("bin").join("uv"),
            h.join(".cargo").join("bin").join("uv"),
        ] {
            if p.is_file() {
                return Ok(p);
            }
        }
    }
    Ok(PathBuf::from("uv"))
}

#[cfg(test)]
mod tests {
    use super::{crash_detail, setup_error_detail};

    #[test]
    fn setup_error_detail_skips_hints() {
        let lines = ["Resolved 78 packages", "error: Failed to build `diffq==0.2.4`", "hint: Build failures usually"]
            .map(String::from);
        assert_eq!(setup_error_detail(&lines).as_deref(), Some("error: Failed to build `diffq==0.2.4`"));
        assert_eq!(setup_error_detail(&[]), None);
    }

    #[test]
    fn crash_detail_names_code_and_fatal_line() {
        let dir = std::env::temp_dir().join("utwo-crash-detail-test.log");
        let tail = vec![
            "Separating...".to_string(),
            "Windows fatal exception: access violation".to_string(),
            "  File \"x.py\", line 1".to_string(),
        ];
        let d = crash_detail(Some(0xC000_0005u32 as i32), &tail, &dir);
        assert!(d.starts_with("exit 0xC0000005 access violation: Windows fatal exception"), "{d}");
        assert!(d.contains("log: "), "{d}");
        let _ = std::fs::remove_file(dir);
    }
}
