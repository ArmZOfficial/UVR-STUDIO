use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter};
use tokio::sync::Mutex;

use crate::worker::WorkerManager;

pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");
const GITHUB_OWNER: &str = "ArmZOfficial";
const GITHUB_REPO: &str = "UVR-STUDIO";

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
#[cfg(target_os = "windows")]
const DETACHED_PROCESS: u32 = 0x0000_0008;
#[cfg(target_os = "windows")]
const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpdateInfo {
    pub current_version: String,
    pub latest_version: String,
    pub has_update: bool,
    pub release_name: String,
    pub release_notes: String,
    pub release_url: String,
    pub published_at: String,
    pub download_url: Option<String>,
    pub asset_name: Option<String>,
    pub asset_size: Option<u64>,
    pub sha256: Option<String>,
    pub ready: bool,
    pub is_dev_mode: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DownloadUpdateRequest {
    pub version: String,
    pub download_url: String,
    pub asset_name: String,
    pub asset_size: Option<u64>,
    pub sha256: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadyUpdate {
    pub version: String,
    pub installer_path: PathBuf,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct UpdateProgressEvent {
    pub version: String,
    pub stage: String,
    pub downloaded: u64,
    pub total: Option<u64>,
    pub percent: Option<f64>,
}

pub struct UpdaterState {
    downloading: AtomicBool,
    ready: Mutex<Option<ReadyUpdate>>,
}

impl UpdaterState {
    pub fn new() -> Self {
        Self {
            downloading: AtomicBool::new(false),
            ready: Mutex::new(None),
        }
    }
}

#[derive(Debug, Deserialize)]
struct GitHubRelease {
    tag_name: String,
    name: Option<String>,
    body: Option<String>,
    html_url: Option<String>,
    published_at: Option<String>,
    #[serde(default)]
    draft: bool,
    #[serde(default)]
    prerelease: bool,
    #[serde(default)]
    assets: Vec<GitHubAsset>,
}

#[derive(Debug, Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
    size: u64,
    digest: Option<String>,
}

fn build_http_client(timeout_secs: u64) -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .user_agent(format!("UTWO-UVR-Studio/{CURRENT_VERSION}"))
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(timeout_secs))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))
}

fn update_cache_dir() -> PathBuf {
    std::env::temp_dir().join("utwo-uvr-update")
}

fn sanitize_asset_name(name: &str) -> String {
    #[cfg(target_os = "macos")]
    let fallback = "UTWO-UVR-Studio.dmg";
    #[cfg(not(target_os = "macos"))]
    let fallback = "UTWO-UVR-Studio-Setup.exe";

    let base = Path::new(name)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(fallback);
    base.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

pub fn normalize_version(raw: &str) -> String {
    raw.trim()
        .trim_start_matches(['v', 'V'])
        .trim()
        .to_string()
}

fn parse_semver_tuple(raw: &str) -> Option<(u64, u64, u64, bool)> {
    let clean = normalize_version(raw);
    let (core, is_pre) = match clean.split_once('-') {
        Some((c, _)) => (c, true),
        None => (clean.as_str(), false),
    };
    let core = core.split('+').next().unwrap_or(core);
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    Some((major, minor, patch, is_pre))
}

/// Returns true strictly when `latest` is a newer version than `current`.
pub fn is_newer_version(latest: &str, current: &str) -> bool {
    let (Some(l), Some(c)) = (parse_semver_tuple(latest), parse_semver_tuple(current)) else {
        return false;
    };
    match (l.0, l.1, l.2).cmp(&(c.0, c.1, c.2)) {
        std::cmp::Ordering::Greater => true,
        std::cmp::Ordering::Less => false,
        std::cmp::Ordering::Equal => !l.3 && c.3,
    }
}

fn parse_sha256_digest(digest: Option<&str>) -> Option<String> {
    let raw = digest?.trim();
    let hex = raw
        .strip_prefix("sha256:")
        .or_else(|| raw.strip_prefix("SHA256:"))
        .unwrap_or(raw)
        .trim();
    if hex.len() == 64 && hex.chars().all(|c| c.is_ascii_hexdigit()) {
        Some(hex.to_ascii_lowercase())
    } else {
        None
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn verify_installer_file(
    path: &Path,
    expected_size: Option<u64>,
    expected_sha256: Option<&str>,
) -> Result<u64, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("Cannot stat installer: {e}"))?;
    let size = meta.len();
    if size < 1024 * 1024 {
        return Err("Downloaded installer file is unexpectedly small or corrupted".to_string());
    }
    if let Some(exp) = expected_size {
        if exp > 0 && size != exp {
            return Err(format!(
                "Installer size mismatch (expected {exp} bytes, got {size})"
            ));
        }
    }

    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot open installer: {e}"))?;
    #[cfg(target_os = "windows")]
    let pe_header = {
        let mut header = [0u8; 2];
        file.read_exact(&mut header)
            .map_err(|e| format!("Cannot read installer header: {e}"))?;
        if &header != b"MZ" {
            return Err("Downloaded file is not a valid Windows executable".to_string());
        }
        header
    };

    if let Some(expected_hex) = expected_sha256 {
        let mut hasher = Sha256::new();
        #[cfg(target_os = "windows")]
        hasher.update(pe_header);
        let mut buf = vec![0u8; 256 * 1024];
        loop {
            let n = file
                .read(&mut buf)
                .map_err(|e| format!("Hash verification read error: {e}"))?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        let actual = hex_lower(&hasher.finalize());
        if !actual.eq_ignore_ascii_case(expected_hex) {
            return Err(format!(
                "SHA-256 checksum mismatch (expected {expected_hex}, got {actual})"
            ));
        }
    }

    Ok(size)
}

#[cfg(target_os = "windows")]
fn pick_setup_asset(assets: &[GitHubAsset]) -> Option<&GitHubAsset> {
    assets
        .iter()
        .find(|a| {
            let low = a.name.to_ascii_lowercase();
            low.starts_with("utwo-uvr-studio-setup") && low.ends_with(".exe")
        })
        .or_else(|| {
            assets
                .iter()
                .find(|a| a.name.to_ascii_lowercase().ends_with(".exe"))
        })
}

#[cfg(target_os = "macos")]
fn pick_setup_asset(assets: &[GitHubAsset]) -> Option<&GitHubAsset> {
    let arch_tags: &[&str] = if cfg!(target_arch = "aarch64") {
        &["arm64", "aarch64"]
    } else {
        &["x64", "x86_64", "intel"]
    };
    assets
        .iter()
        .find(|a| {
            let low = a.name.to_ascii_lowercase();
            low.ends_with(".dmg") && arch_tags.iter().any(|tag| low.contains(tag))
        })
        .or_else(|| {
            assets.iter().find(|a| {
                let low = a.name.to_ascii_lowercase();
                low.ends_with(".dmg") && low.contains("universal")
            })
        })
        .or_else(|| {
            assets
                .iter()
                .find(|a| a.name.to_ascii_lowercase().ends_with(".dmg"))
        })
}

#[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
fn pick_setup_asset(_assets: &[GitHubAsset]) -> Option<&GitHubAsset> {
    None
}

async fn fallback_check_via_redirect(client: &reqwest::Client) -> Result<GitHubRelease, String> {
    let url = format!("https://github.com/{GITHUB_OWNER}/{GITHUB_REPO}/releases/latest");
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("Fallback update check failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("GitHub releases returned HTTP {}", resp.status()));
    }
    let final_url = resp.url().to_string();
    let tag = final_url
        .rsplit("/tag/")
        .next()
        .filter(|s| !s.is_empty() && *s != final_url)
        .ok_or_else(|| "Could not determine latest release tag from GitHub".to_string())?
        .split(['?', '#'])
        .next()
        .unwrap_or("")
        .to_string();

    let clean_ver = normalize_version(&tag);
    #[cfg(target_os = "macos")]
    let asset_name = {
        let arch = if cfg!(target_arch = "aarch64") {
            "arm64"
        } else {
            "x64"
        };
        format!("UTWO-UVR-Studio-{clean_ver}-macos-{arch}.dmg")
    };
    #[cfg(not(target_os = "macos"))]
    let asset_name = format!("UTWO-UVR-Studio-Setup-{clean_ver}.exe");
    let download_url = format!(
        "https://github.com/{GITHUB_OWNER}/{GITHUB_REPO}/releases/download/{tag}/{asset_name}"
    );
    let head = client.head(&download_url).send().await.ok();
    let (has_asset, size) = match head {
        Some(h) if h.status().is_success() => (true, h.content_length().unwrap_or(0)),
        _ => (false, 0),
    };

    let assets = if has_asset {
        vec![GitHubAsset {
            name: asset_name,
            browser_download_url: download_url,
            size,
            digest: None,
        }]
    } else {
        Vec::new()
    };

    Ok(GitHubRelease {
        tag_name: tag.clone(),
        name: Some(format!("UTWO UVR Studio {clean_ver}")),
        body: None,
        html_url: Some(final_url),
        published_at: None,
        draft: false,
        prerelease: false,
        assets,
    })
}

pub async fn check_for_update(
    project_root: &Path,
    updater: &UpdaterState,
) -> Result<UpdateInfo, String> {
    let client = build_http_client(20)?;
    let api_url =
        format!("https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_REPO}/releases/latest");

    let resp = client
        .get(&api_url)
        .header("Accept", "application/vnd.github+json")
        .send()
        .await
        .map_err(|e| format!("Network error while checking updates: {e}"))?;

    let release: GitHubRelease = if resp.status().is_success() {
        resp.json::<GitHubRelease>()
            .await
            .map_err(|e| format!("Invalid GitHub release payload: {e}"))?
    } else if resp.status().as_u16() == 403 || resp.status().as_u16() == 429 {
        fallback_check_via_redirect(&client).await?
    } else if resp.status().as_u16() == 404 {
        return Ok(UpdateInfo {
            current_version: CURRENT_VERSION.to_string(),
            latest_version: CURRENT_VERSION.to_string(),
            has_update: false,
            release_name: String::new(),
            release_notes: String::new(),
            release_url: format!("https://github.com/{GITHUB_OWNER}/{GITHUB_REPO}/releases"),
            published_at: String::new(),
            download_url: None,
            asset_name: None,
            asset_size: None,
            sha256: None,
            ready: false,
            is_dev_mode: project_root.join(".git").exists(),
        });
    } else {
        return Err(format!("GitHub API returned HTTP {}", resp.status()));
    };

    let latest_version = normalize_version(&release.tag_name);
    let has_update =
        !release.draft && !release.prerelease && is_newer_version(&latest_version, CURRENT_VERSION);

    let asset = pick_setup_asset(&release.assets);
    let download_url = asset.map(|a| a.browser_download_url.clone());
    let asset_name = asset.map(|a| a.name.clone());
    let asset_size = asset.and_then(|a| (a.size > 0).then_some(a.size));
    let sha256 = asset.and_then(|a| parse_sha256_digest(a.digest.as_deref()));

    // Reuse an already downloaded & verified installer if present in cache
    let mut ready = false;
    if has_update {
        if let Some(ref name) = asset_name {
            let cached = update_cache_dir().join(sanitize_asset_name(name));
            if cached.is_file() {
                let cached_clone = cached.clone();
                let sha_clone = sha256.clone();
                if let Ok(Ok(sz)) = tokio::task::spawn_blocking(move || {
                    verify_installer_file(&cached_clone, asset_size, sha_clone.as_deref())
                })
                .await
                {
                    ready = true;
                    *updater.ready.lock().await = Some(ReadyUpdate {
                        version: latest_version.clone(),
                        installer_path: cached,
                        size_bytes: sz,
                    });
                }
            }
        }
    }

    Ok(UpdateInfo {
        current_version: CURRENT_VERSION.to_string(),
        latest_version,
        has_update,
        release_name: release.name.unwrap_or_else(|| release.tag_name.clone()),
        release_notes: release.body.unwrap_or_default(),
        release_url: release
            .html_url
            .unwrap_or_else(|| format!("https://github.com/{GITHUB_OWNER}/{GITHUB_REPO}/releases")),
        published_at: release.published_at.unwrap_or_default(),
        download_url,
        asset_name,
        asset_size,
        sha256,
        ready,
        is_dev_mode: project_root.join(".git").exists(),
    })
}

pub async fn download_update(
    app: &AppHandle,
    updater: &UpdaterState,
    req: DownloadUpdateRequest,
) -> Result<ReadyUpdate, String> {
    let safe_name = sanitize_asset_name(&req.asset_name);
    let cache_dir = update_cache_dir();
    let final_path = cache_dir.join(&safe_name);

    // Return immediately if already downloaded & verified
    if final_path.is_file() {
        let fp = final_path.clone();
        let sha = req.sha256.clone();
        if let Ok(Ok(size_bytes)) = tokio::task::spawn_blocking(move || {
            verify_installer_file(&fp, req.asset_size, sha.as_deref())
        })
        .await
        {
            let ready = ReadyUpdate {
                version: req.version.clone(),
                installer_path: final_path,
                size_bytes,
            };
            *updater.ready.lock().await = Some(ready.clone());
            let _ = app.emit(
                "update-progress",
                UpdateProgressEvent {
                    version: req.version,
                    stage: "ready".to_string(),
                    downloaded: size_bytes,
                    total: Some(size_bytes),
                    percent: Some(100.0),
                },
            );
            return Ok(ready);
        }
    }

    if updater
        .downloading
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return Err("Update download is already in progress".to_string());
    }

    struct ResetGuard<'a>(&'a AtomicBool);
    impl Drop for ResetGuard<'_> {
        fn drop(&mut self) {
            self.0.store(false, Ordering::SeqCst);
        }
    }
    let _guard = ResetGuard(&updater.downloading);

    std::fs::create_dir_all(&cache_dir)
        .map_err(|e| format!("Failed creating update cache folder: {e}"))?;

    let part_path = cache_dir.join(format!("{safe_name}.part"));
    let _ = std::fs::remove_file(&part_path);

    let client = build_http_client(300)?;
    let resp = client
        .get(&req.download_url)
        .send()
        .await
        .map_err(|e| format!("Update download failed: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!(
            "Update download returned HTTP {}",
            resp.status()
        ));
    }

    let total = resp.content_length().or(req.asset_size);
    let mut file = std::fs::File::create(&part_path)
        .map_err(|e| format!("Cannot create temp update file: {e}"))?;
    let mut hasher = Sha256::new();
    let mut downloaded: u64 = 0;
    let mut last_emit = Instant::now() - Duration::from_secs(1);

    let mut stream = resp.bytes_stream();
    while let Some(chunk_res) = stream.next().await {
        let chunk = match chunk_res {
            Ok(c) => c,
            Err(e) => {
                drop(file);
                let _ = std::fs::remove_file(&part_path);
                return Err(format!("Download interrupted: {e}"));
            }
        };
        if let Err(e) = file.write_all(&chunk) {
            drop(file);
            let _ = std::fs::remove_file(&part_path);
            return Err(format!("Failed writing update file: {e}"));
        }
        hasher.update(&chunk);
        downloaded += chunk.len() as u64;

        if last_emit.elapsed() >= Duration::from_millis(120) {
            let pct = total
                .filter(|&t| t > 0)
                .map(|t| ((downloaded as f64 / t as f64) * 100.0).min(100.0));
            let _ = app.emit(
                "update-progress",
                UpdateProgressEvent {
                    version: req.version.clone(),
                    stage: "downloading".to_string(),
                    downloaded,
                    total,
                    percent: pct,
                },
            );
            last_emit = Instant::now();
        }
    }

    if let Err(e) = file.flush() {
        drop(file);
        let _ = std::fs::remove_file(&part_path);
        return Err(format!("Failed flushing update file: {e}"));
    }
    drop(file);

    let _ = app.emit(
        "update-progress",
        UpdateProgressEvent {
            version: req.version.clone(),
            stage: "verifying".to_string(),
            downloaded,
            total: total.or(Some(downloaded)),
            percent: Some(100.0),
        },
    );

    // Verify integrity
    if downloaded < 1024 * 1024 {
        let _ = std::fs::remove_file(&part_path);
        return Err("Downloaded update is unexpectedly small or corrupted".to_string());
    }
    if let Some(exp_size) = req.asset_size {
        if exp_size > 0 && downloaded != exp_size {
            let _ = std::fs::remove_file(&part_path);
            return Err(format!(
                "Update size mismatch (expected {exp_size} bytes, got {downloaded})"
            ));
        }
    }
    if let Some(ref expected_hex) = req.sha256 {
        let actual = hex_lower(&hasher.finalize());
        if !actual.eq_ignore_ascii_case(expected_hex) {
            let _ = std::fs::remove_file(&part_path);
            return Err("Update checksum verification failed".to_string());
        }
    }
    // Verify PE header ("MZ") on Windows
    #[cfg(target_os = "windows")]
    {
        let mut f = std::fs::File::open(&part_path)
            .map_err(|e| format!("Cannot re-open update file: {e}"))?;
        let mut hdr = [0u8; 2];
        if f.read_exact(&mut hdr).is_err() || &hdr != b"MZ" {
            drop(f);
            let _ = std::fs::remove_file(&part_path);
            return Err("Downloaded update is not a valid Windows executable".to_string());
        }
    }

    let _ = std::fs::remove_file(&final_path);
    std::fs::rename(&part_path, &final_path)
        .map_err(|e| format!("Failed finalizing update file: {e}"))?;

    // Clean up stale installers from older versions
    if let Ok(entries) = std::fs::read_dir(&cache_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p != final_path && p.is_file() {
                let _ = std::fs::remove_file(p);
            }
        }
    }

    let ready = ReadyUpdate {
        version: req.version.clone(),
        installer_path: final_path,
        size_bytes: downloaded,
    };
    *updater.ready.lock().await = Some(ready.clone());

    let _ = app.emit(
        "update-progress",
        UpdateProgressEvent {
            version: req.version,
            stage: "ready".to_string(),
            downloaded,
            total: Some(downloaded),
            percent: Some(100.0),
        },
    );

    Ok(ready)
}

pub async fn install_update_and_restart(
    app: &AppHandle,
    project_root: &Path,
    worker: &WorkerManager,
    updater: &UpdaterState,
    lang: Option<String>,
) -> Result<(), String> {
    if project_root.join(".git").exists() {
        return Err(
            "Auto-update install is disabled inside a Git development folder so your source code isn't overwritten."
                .to_string(),
        );
    }

    let ready = updater
        .ready
        .lock()
        .await
        .clone()
        .ok_or_else(|| "No downloaded update is ready to install".to_string())?;

    if !ready.installer_path.is_file() {
        return Err("Downloaded update file is missing; please check for updates again".to_string());
    }

    // Stop the Python AI worker cleanly before exiting
    worker.shutdown().await;

    #[cfg(target_os = "windows")]
    {
        let mut cmd = std::process::Command::new(&ready.installer_path);
        cmd.arg("--update")
            .arg("--dir")
            .arg(project_root)
            .arg("--wait-pid")
            .arg(std::process::id().to_string());

        if let Some(l) = lang.filter(|s| s == "th" || s == "en") {
            cmd.arg("--lang").arg(l);
        }

        use std::os::windows::process::CommandExt;
        cmd.creation_flags(DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);

        cmd.spawn()
            .map_err(|e| format!("Failed launching updater: {e}"))?;
    }

    #[cfg(target_os = "macos")]
    {
        let _ = lang;
        std::process::Command::new("open")
            .arg(&ready.installer_path)
            .spawn()
            .map_err(|e| format!("Failed opening DMG updater: {e}"))?;
    }

    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        let _ = lang;
        return Err("Automatic install is not supported on this OS".to_string());
    }

    // Exit the app so the installer can replace files immediately and relaunch
    app.exit(0);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_semver_comparison() {
        assert!(is_newer_version("v0.1.10", "0.1.9"));
        assert!(is_newer_version("0.2.0", "0.1.9"));
        assert!(is_newer_version("1.0.0", "0.9.99"));
        assert!(!is_newer_version("v0.1.9", "0.1.9"));
        assert!(!is_newer_version("0.1.8", "0.1.9"));
        assert!(!is_newer_version("0.1.9-beta.1", "0.1.9"));
        assert!(is_newer_version("0.1.9", "0.1.9-beta.1"));
        assert!(!is_newer_version("invalid", "0.1.9"));
    }

    #[test]
    fn test_sha256_digest_parsing() {
        let valid = "sha256:a1cf10cbd08c196fe2464c50b52fd103a57c3cf0684ab9ca9f013468dff9bc46";
        assert_eq!(
            parse_sha256_digest(Some(valid)).as_deref(),
            Some("a1cf10cbd08c196fe2464c50b52fd103a57c3cf0684ab9ca9f013468dff9bc46")
        );
        assert_eq!(parse_sha256_digest(Some("sha256:short")), None);
        assert_eq!(parse_sha256_digest(None), None);
    }
}
