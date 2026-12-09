use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use tauri::{AppHandle, Emitter};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::{oneshot, Mutex};

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProgressEvent {
    pub id: u64,
    pub stage: String,
    pub percent: Option<f64>,
    pub message: String,
}

pub struct WorkerManager {
    project_root: PathBuf,
    stdin: Arc<Mutex<Option<ChildStdin>>>,
    child: Arc<Mutex<Option<Child>>>,
    pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Result<Value, String>>>>>,
    next_id: AtomicU64,
}

impl WorkerManager {
    pub fn new(project_root: PathBuf) -> Self {
        Self {
            project_root,
            stdin: Arc::new(Mutex::new(None)),
            child: Arc::new(Mutex::new(None)),
            pending: Arc::new(Mutex::new(HashMap::new())),
            next_id: AtomicU64::new(1),
        }
    }

    pub async fn ensure_started(&self, app: &AppHandle) -> Result<(), String> {
        {
            let mut guard = self.child.lock().await;
            if let Some(child) = guard.as_mut() {
                if let Ok(None) = child.try_wait() {
                    return Ok(());
                }
            }
        }

        let python_exe = self
            .project_root
            .join("worker")
            .join(".venv")
            .join("Scripts")
            .join("python.exe");
        let worker_script = self.project_root.join("worker").join("worker.py");

        if !python_exe.exists() {
            return Err(format!(
                "CUDA worker environment not found at {}. Run `uv sync --directory worker --python 3.11`.",
                python_exe.display()
            ));
        }
        if !worker_script.exists() {
            return Err(format!(
                "Worker script missing at {}",
                worker_script.display()
            ));
        }

        let mut cmd = Command::new(&python_exe);
        cmd.arg("-u")
            .arg(&worker_script)
            .current_dir(self.project_root.join("worker"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true);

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

        // Stdout reader task (JSON-lines protocol)
        let pending_clone = Arc::clone(&self.pending);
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

            // Worker closed — fail any pending calls
            if let Some(tx) = ready_tx_out.lock().await.take() {
                let _ = tx.send(Err("Worker exited before signaling ready".to_string()));
            }
            let mut map = pending_clone.lock().await;
            for (_, tx) in map.drain() {
                let _ = tx.send(Err("CUDA worker terminated unexpectedly".to_string()));
            }
        });

        // Stderr reader task (emit diagnostics to frontend console / logs)
        let app_err = app.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                if !line.trim().is_empty() {
                    let _ = app_err.emit("worker-log", line);
                }
            }
        });

        match tokio::time::timeout(std::time::Duration::from_secs(30), ready_rx).await {
            Ok(Ok(Ok(()))) => Ok(()),
            Ok(Ok(Err(e))) => Err(e),
            Ok(Err(_)) => Err("Worker handshake channel closed".to_string()),
            Err(_) => Err("Timed out waiting for CUDA worker startup".to_string()),
        }
    }

    pub async fn request(&self, app: &AppHandle, mut payload: Value) -> Result<Value, String> {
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

    pub async fn shutdown(&self) {
        if let Some(mut child) = self.child.lock().await.take() {
            let _ = child.kill().await;
        }
        *self.stdin.lock().await = None;
    }
}
