//! UTWO UVR Studio setup — a rustup-init style console installer.
//!
//!   UTWO-UVR-Studio-Setup.exe              interactive install / update
//!   UTWO-UVR-Studio-Setup.exe -y           install with defaults, no questions
//!   uninstall.exe  (or --uninstall)        remove the app
//!
//! The app, worker sources, setup.bat and uv.exe are embedded (see build.rs).
//! The AI engine (Python + PyTorch, ~5 GB) is installed by setup.bat through uv,
//! and AI models download on first use, so the installer itself stays small.

mod sys;
mod text;
mod ui;

use std::fs;
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use text::T;

const APP_EXE: &str = "UTWO UVR Studio.exe";
const LNK_APP: &str = "UTWO UVR Studio";
const LNK_ENGINE: &str = "UVR Studio - Set up AI engine";
const UNINSTALLER: &str = "uninstall.exe";
const VERSION: &str = env!("APP_VERSION");
const GB: u64 = 1024 * 1024 * 1024;

static PAYLOAD: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/payload.deflate"));

#[derive(Default)]
struct Args {
    yes: bool,
    uninstall: bool,
    update: bool,
    relaunch: bool,
    self_delete: bool,
    wait_pid: Option<u32>,
    no_engine: bool,
    no_desktop: bool,
    lang: Option<String>,
    dir: Option<PathBuf>,
    help: bool,
}

fn parse_args() -> Args {
    let mut a = Args::default();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-y" | "--yes" => a.yes = true,
            "--uninstall" => a.uninstall = true,
            "--update" => {
                a.update = true;
                a.yes = true;
                a.relaunch = true;
                a.self_delete = true;
            }
            "--relaunch" => a.relaunch = true,
            "--self-delete" => a.self_delete = true,
            "--wait-pid" => a.wait_pid = it.next().and_then(|s| s.parse::<u32>().ok()),
            "--no-engine" => a.no_engine = true,
            "--no-desktop" => a.no_desktop = true,
            "--lang" => a.lang = it.next(),
            "--dir" => a.dir = it.next().map(PathBuf::from),
            "-h" | "--help" | "/?" => a.help = true,
            _ => {}
        }
    }
    let me = std::env::current_exe().ok();
    if me.as_ref().and_then(|p| p.file_name()).is_some_and(|n| n.eq_ignore_ascii_case(UNINSTALLER)) {
        a.uninstall = true;
    }
    a
}

struct Gpu {
    name: Option<String>,
    cuda: bool,
}

fn detect_gpu() -> Gpu {
    let Some(nsmi) = sys::find_nvidia_smi() else {
        return Gpu { name: None, cuda: false };
    };
    let exe = nsmi.to_string_lossy().to_string();
    let out = sys::capture(
        &exe,
        &["--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"],
    );
    if let Some(text) = out {
        let mut best_name: Option<String> = None;
        let mut best_cuda = false;
        for line in text.lines() {
            let mut parts = line.split(',');
            let Some(raw_name) = parts.next().map(str::trim).filter(|s| !s.is_empty()) else {
                continue;
            };
            let Some(cc) = parts.next().and_then(|s| s.trim().parse::<f32>().ok()) else {
                continue;
            };
            let drv_major: u32 = parts
                .next()
                .and_then(|s| s.trim().split('.').next())
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let ok_cuda = cc >= 7.5 && (drv_major == 0 || drv_major >= 528);
            if best_name.is_none() || (ok_cuda && !best_cuda) {
                best_name = Some(raw_name.to_string());
                best_cuda = ok_cuda;
            }
        }
        return Gpu { name: best_name, cuda: best_cuda };
    }
    Gpu { name: None, cuda: false }
}

impl Gpu {
    fn backend(&self) -> &'static str {
        if self.cuda { "CUDA 12.8" } else { "DirectML / CPU" }
    }
}

struct Opts {
    dir: PathBuf,
    engine: bool,
    desktop: bool,
    is_update: bool,
    wait_pid: Option<u32>,
}

fn main() {
    let args = parse_args();
    sys::init_console("UTWO UVR Studio Setup");
    let t: &T = match args.lang.as_deref() {
        Some("th") => &text::TH,
        Some("en") => &text::EN,
        _ if sys::windows_is_thai() => &text::TH,
        _ => &text::EN,
    };
    if args.help {
        print_help();
        return;
    }
    let code = if args.uninstall { uninstall(t, &args) } else { install(t, &args) };
    ui::out(ui::RESET);
    std::process::exit(code);
}

fn print_help() {
    ui::banner("AI stem separator", VERSION);
    ui::para(
        "USAGE:  UTWO-UVR-Studio-Setup.exe [options]\n\n\
         -y, --yes        install with the default options, ask nothing\n\
         --update         silent in-place update, skips unchanged AI engine, relaunches app\n\
         --relaunch       launch UTWO UVR Studio when finished\n\
         --dir <path>     install folder\n\
         --no-engine      don't set up the AI engine now\n\
         --no-desktop     no desktop shortcut\n\
         --lang th|en     installer language\n\
         --uninstall      remove UTWO UVR Studio",
    );
    ui::line("");
}

fn default_dir() -> PathBuf {
    sys::reg_get_str("InstallLocation")
        .map(PathBuf::from)
        .filter(|p| p.join(APP_EXE).exists())
        .unwrap_or_else(|| sys::local_app_data().join("Programs").join("UTWO UVR Studio"))
}

fn engine_present(dir: &Path) -> bool {
    let venv = dir.join("worker").join(".venv");
    let sp = venv.join("Lib").join("site-packages");
    venv.join("Scripts").join("python.exe").is_file()
        && sp.join("torch").join("__init__.py").is_file()
        && sp.join("audio_separator").join("__init__.py").is_file()
}

// ── install ─────────────────────────────────────────────────────────────

fn install(t: &T, args: &Args) -> i32 {
    let dir = args.dir.clone().unwrap_or_else(default_dir);
    let desktop = if args.no_desktop {
        false
    } else if args.update {
        sys::has_desktop_shortcut(LNK_APP)
    } else {
        true
    };
    let mut o = Opts {
        dir,
        engine: !args.no_engine,
        desktop,
        is_update: args.update,
        wait_pid: args.wait_pid,
    };
    let gpu = detect_gpu();

    if !args.update {
        ui::banner(t.tagline, VERSION);
        ui::heading(t.welcome);
        ui::line("");
        ui::para(t.intro);

        loop {
            show_options(t, &o, &gpu);
            if args.yes {
                break;
            }
            ui::line("");
            ui::menu(&[t.m_proceed, t.m_custom, t.m_cancel]);
            match ui::prompt("").as_str() {
                "" | "1" => break,
                "2" => customize(t, &mut o),
                "3" => {
                    ui::line("");
                    ui::line(&format!("  {}", ui::paint(ui::SOFT, t.cancelled)));
                    ui::wait_enter(t.press_close);
                    return 0;
                }
                _ => {}
            }
        }
    }

    match run_install(t, &o, &gpu) {
        Ok(engine_ready) => {
            if !args.update {
                ui::line("");
                if engine_ready {
                    ui::line(&format!("  {} {}", ui::paint(ui::OK, "✓"), ui::bold(ui::FG, t.done)));
                    ui::line(&format!("    {}", ui::paint(ui::MUTED, t.done_hint)));
                    if !args.yes {
                        ui::wait_enter(t.press_launch);
                        launch(&o.dir);
                    }
                } else {
                    ui::line(&format!("  {} {}", ui::paint(ui::WARN, "!"), ui::bold(ui::FG, t.done_warn)));
                    if !args.yes {
                        ui::wait_enter(t.press_close);
                    }
                }
            }
            if args.relaunch {
                launch(&o.dir);
            }
            if args.self_delete {
                schedule_self_delete(&o.dir);
            }
            0
        }
        Err(e) => {
            if args.update {
                let _ = fs::write(
                    o.dir.join("update-log.txt"),
                    format!("Update to {VERSION} failed: {e}\n"),
                );
                sys::ensure_console("UTWO UVR Studio Update");
                ui::banner(t.tagline, VERSION);
            }
            ui::line("");
            ui::error(t.err, &e.to_string());
            if !args.yes || args.update {
                ui::wait_enter(t.press_close);
            }
            1
        }
    }
}

fn show_options(t: &T, o: &Opts, gpu: &Gpu) {
    ui::line("");
    ui::heading(t.options_title);
    ui::line("");
    let engine = if !o.engine {
        t.engine_skip.to_string()
    } else if engine_present(&o.dir) {
        t.engine_update.to_string()
    } else {
        t.engine_new.replace("{backend}", gpu.backend())
    };
    let gpu_line = match &gpu.name {
        Some(n) => format!("{n} · {}", gpu.backend()),
        None => t.gpu_none.to_string(),
    };
    let free = sys::free_space(&o.dir);
    let mut rows = vec![
        (t.l_dir, o.dir.display().to_string()),
        (t.l_gpu, gpu_line),
        (t.l_engine, engine),
        (t.l_desktop, (if o.desktop { t.yes } else { t.no }).to_string()),
    ];
    if let Some(f) = free {
        rows.push((t.l_space, ui::bytes(f)));
    }
    ui::options(&rows);
    if let Some(f) = free {
        if o.engine && !engine_present(&o.dir) && f < 10 * GB {
            ui::line("");
            ui::warn(&t.low_space.replace("{free}", &ui::bytes(f)));
        }
    }
}

fn customize(t: &T, o: &mut Opts) {
    let d = ui::prompt(&format!("{}\n  {}", t.q_dir, ui::paint(ui::FAINT, &o.dir.display().to_string())));
    let d = d.trim_matches('"').trim();
    if !d.is_empty() {
        o.dir = PathBuf::from(d);
    }
    o.engine = ui::ask_yes(t.q_engine, true);
    o.desktop = ui::ask_yes(t.q_desktop, true);
}

const ENGINE_DEP_FILES: &[&str] = &[
    "worker/pyproject-cuda.toml",
    "worker/pyproject-directml.toml",
    "worker/uv-cuda.lock",
];

fn snapshot_files(dir: &Path, rels: &[&str]) -> Vec<Option<Vec<u8>>> {
    rels.iter().map(|r| fs::read(dir.join(r)).ok()).collect()
}

/// Returns whether the AI engine is ready when done.
fn run_install(t: &T, o: &Opts, gpu: &Gpu) -> io::Result<bool> {
    const STEPS: usize = 4;
    let dir = &o.dir;

    // 1. files
    if !o.is_update {
        ui::step(1, STEPS, t.s_files);
    }
    if let Some(pid) = o.wait_pid {
        sys::wait_for_pid(pid, 10_000);
    }
    if sys::close_running_from(dir) {
        if !o.is_update {
            ui::info(t.closing_app);
        }
        thread::sleep(Duration::from_millis(800));
    }

    let had_engine = engine_present(dir);
    let prev_deps = if o.is_update {
        Some(snapshot_files(dir, ENGINE_DEP_FILES))
    } else {
        None
    };

    fs::create_dir_all(dir)?;
    let n = extract(dir, !o.is_update)?;
    fs::create_dir_all(dir.join("models"))?;
    fs::create_dir_all(dir.join("output"))?;
    if let Ok(me) = std::env::current_exe() {
        let target = dir.join(UNINSTALLER);
        if !same_file(&me, &target) {
            copy_with_retry(&me, &target)?;
        }
    }
    if !o.is_update {
        ui::ok(&t.files_ok.replace("{n}", &n.to_string()).replace("{dir}", &dir.display().to_string()));
    }

    let deps_changed = match prev_deps {
        Some(prev) => snapshot_files(dir, ENGINE_DEP_FILES) != prev,
        None => true,
    };
    let need_engine_sync = o.engine && (!o.is_update || !had_engine || deps_changed);

    // 2. AI engine (and Windows runtimes if missing)
    if !o.is_update {
        ui::step(2, STEPS, t.s_engine);
    }
    let engine_ready = if need_engine_sync {
        if o.is_update {
            // Dependency files changed or engine missing: show console progress so the user knows why it takes a moment.
            sys::ensure_console("UTWO UVR Studio Update");
            ui::banner(t.tagline, VERSION);
            ui::step(2, STEPS, t.s_engine);
        }
        if !sys::has_vcredist_x64() {
            let live = ui::Live::start(t.vcredist_busy);
            let ok = sys::install_vcredist_x64();
            live.stop();
            if ok {
                ui::ok(t.vcredist_ok);
            } else {
                ui::warn(t.vcredist_warn);
            }
        }
        if !sys::has_webview2() {
            let live = ui::Live::start(t.webview2_busy);
            let ok = sys::install_webview2();
            live.stop();
            if ok {
                ui::ok(t.webview2_ok);
            } else {
                ui::warn(t.webview2_warn);
            }
        }
        ui::info(t.engine_note);
        run_engine(t, dir, gpu)
    } else if o.is_update {
        true
    } else {
        ui::info(if o.engine { t.engine_unchanged } else { t.engine_skipped });
        engine_present(dir)
    };

    // 3. shortcuts
    if !o.is_update {
        ui::step(3, STEPS, t.s_shortcuts);
    }
    let exe = dir.join(APP_EXE);
    sys::shortcut("Programs", LNK_APP, &exe, &exe, dir, "UTWO UVR Studio");
    sys::shortcut("Programs", LNK_ENGINE, &dir.join("setup.bat"), &exe, dir, "Set up or repair the UVR Studio AI engine");
    if o.desktop {
        sys::shortcut("Desktop", LNK_APP, &exe, &exe, dir, "UTWO UVR Studio");
    }
    if !o.is_update {
        ui::ok(&t.shortcuts_ok.replace("{desktop}", if o.desktop { " · Desktop" } else { "" }));
    }

    // 4. uninstaller entry
    if !o.is_update {
        ui::step(4, STEPS, t.s_register);
    }
    let un = dir.join(UNINSTALLER);
    sys::reg_set_str("DisplayName", "UTWO UVR Studio");
    sys::reg_set_str("DisplayVersion", VERSION);
    sys::reg_set_str("Publisher", "UTWO");
    sys::reg_set_str("DisplayIcon", &exe.display().to_string());
    sys::reg_set_str("InstallLocation", &dir.display().to_string());
    sys::reg_set_str("UninstallString", &format!("\"{}\"", un.display()));
    sys::reg_set_str("QuietUninstallString", &format!("\"{}\" -y", un.display()));
    sys::reg_set_dword("NoModify", 1);
    sys::reg_set_dword("NoRepair", 1);
    sys::reg_set_dword("EstimatedSize", (sys::dir_size(dir) / 1024).min(u32::MAX as u64) as u32);
    if !o.is_update {
        ui::ok(t.register_ok);
    }

    Ok(engine_ready)
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (fs::canonicalize(a), fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

fn create_file_with_retry(path: &Path) -> io::Result<fs::File> {
    let mut last_err = None;
    for attempt in 0..30 {
        match fs::File::create(path) {
            Ok(f) => return Ok(f),
            Err(e) => {
                last_err = Some(e);
                if attempt < 29 {
                    thread::sleep(Duration::from_millis(150));
                }
            }
        }
    }
    Err(last_err.unwrap())
}

fn copy_with_retry(src: &Path, dst: &Path) -> io::Result<u64> {
    let mut last_err = None;
    for attempt in 0..20 {
        match fs::copy(src, dst) {
            Ok(n) => return Ok(n),
            Err(e) => {
                last_err = Some(e);
                if attempt < 19 {
                    thread::sleep(Duration::from_millis(150));
                }
            }
        }
    }
    Err(last_err.unwrap())
}

/// Unpack the embedded payload with an optional progress bar. Returns the file count.
fn extract(dir: &Path, show_bar: bool) -> io::Result<usize> {
    let total: u64 = env!("PAYLOAD_TOTAL").parse().unwrap_or(0);
    let mut dec = flate2::read::DeflateDecoder::new(PAYLOAD);
    let (mut done, mut count) = (0u64, 0usize);
    let mut last = Instant::now() - Duration::from_secs(1);
    let mut buf = vec![0u8; 256 * 1024];
    loop {
        let mut lb = [0u8; 2];
        match dec.read_exact(&mut lb) {
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            r => r?,
        }
        let mut name = vec![0u8; u16::from_le_bytes(lb) as usize];
        dec.read_exact(&mut name)?;
        let name = String::from_utf8_lossy(&name).replace('/', "\\");
        let mut sb = [0u8; 8];
        dec.read_exact(&mut sb)?;
        let mut left = u64::from_le_bytes(sb);

        let path = dir.join(&name);
        if let Some(p) = path.parent() {
            fs::create_dir_all(p)?;
        }
        let mut f = BufWriter::new(create_file_with_retry(&path)?);
        while left > 0 {
            let k = left.min(buf.len() as u64) as usize;
            dec.read_exact(&mut buf[..k])?;
            f.write_all(&buf[..k])?;
            left -= k as u64;
            done += k as u64;
            if show_bar && last.elapsed() > Duration::from_millis(50) {
                ui::bar(done, total);
                last = Instant::now();
            }
        }
        f.flush()?;
        count += 1;
    }
    if show_bar {
        ui::bar(total, total);
        ui::bar_end();
    }
    Ok(count)
}

/// Run setup.bat /silent and stream its output under a spinner. Full log → setup-log.txt.
fn run_engine(t: &T, dir: &Path, gpu: &Gpu) -> bool {
    let bat = dir.join("setup.bat");
    let child = Command::new("cmd")
        .raw_arg(format!("/d /s /c \"\"{}\" /silent\"", bat.display()))
        .current_dir(dir)
        .env("PYTHONUTF8", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .creation_flags(sys::CREATE_NO_WINDOW)
        .spawn();
    let mut child = match child {
        Ok(c) => c,
        Err(e) => {
            ui::error(t.err, &e.to_string());
            return false;
        }
    };

    let live = Arc::new(ui::Live::start(&t.engine_busy.replace("{backend}", gpu.backend())));
    let log = Arc::new(Mutex::new(fs::File::create(dir.join("setup-log.txt")).ok()));
    let max = sys::term_width().saturating_sub(12);
    let pump = |r: Box<dyn Read + Send>| {
        let (live, log) = (live.clone(), log.clone());
        thread::spawn(move || {
            let mut rd = BufReader::new(r);
            let mut raw = Vec::new();
            while rd.read_until(b'\n', &mut raw).map(|n| n > 0).unwrap_or(false) {
                let s = String::from_utf8_lossy(&raw).to_string();
                raw.clear();
                if let Some(f) = log.lock().unwrap().as_mut() {
                    let _ = f.write_all(s.as_bytes());
                }
                // keep only what a \r-redrawn line would finally show
                let s = s.trim_end_matches(['\r', '\n']).rsplit('\r').next().unwrap_or("").trim();
                if !s.is_empty() && !s.starts_with("====") {
                    live.log(s, max);
                }
            }
        })
    };
    let a = pump(Box::new(child.stdout.take().unwrap()));
    let b = pump(Box::new(child.stderr.take().unwrap()));
    let status = child.wait();
    let _ = a.join();
    let _ = b.join();
    let took = live.stop();

    if status.map(|s| s.success()).unwrap_or(false) && engine_present(dir) {
        ui::ok(&t.engine_ok.replace("{time}", &ui::elapsed(took)));
        true
    } else {
        ui::line("");
        for (i, l) in t.engine_fail.lines().enumerate() {
            if i == 0 {
                ui::warn(l.trim());
            } else {
                ui::line(&format!("           {}", ui::paint(ui::FG2, l.trim())));
            }
        }
        ui::info(&format!("log: {}", dir.join("setup-log.txt").display()));
        false
    }
}

fn launch(dir: &Path) {
    let _ = Command::new(dir.join(APP_EXE))
        .current_dir(dir)
        .creation_flags(sys::DETACHED_PROCESS | sys::CREATE_NEW_PROCESS_GROUP)
        .spawn();
}

/// Remove a downloaded temp installer after it exits (never deletes the installed uninstaller).
fn schedule_self_delete(install_dir: &Path) {
    let Ok(me) = std::env::current_exe() else {
        return;
    };
    let un = install_dir.join(UNINSTALLER);
    if same_file(&me, &un) {
        return;
    }
    let _ = Command::new("cmd")
        .raw_arg(format!(
            "/d /c ping -n 3 127.0.0.1 >nul & del /f /q \"{}\"",
            me.display()
        ))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(sys::DETACHED_PROCESS | sys::CREATE_NO_WINDOW)
        .spawn();
}

// ── uninstall ───────────────────────────────────────────────────────────

fn uninstall(t: &T, args: &Args) -> i32 {
    ui::banner(t.tagline, VERSION);
    let me = std::env::current_exe().ok();
    let dir = args
        .dir
        .clone()
        .or_else(|| {
            me.as_ref()
                .filter(|p| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(UNINSTALLER)))
                .and_then(|p| p.parent().map(Path::to_path_buf))
        })
        .or_else(|| sys::reg_get_str("InstallLocation").map(PathBuf::from));

    let Some(dir) = dir.filter(|d| d.join(APP_EXE).exists() || d.join("worker").exists()) else {
        ui::line(&format!("  {}", ui::paint(ui::SOFT, t.un_missing)));
        if !args.yes {
            ui::wait_enter(t.press_close);
        }
        return 1;
    };

    ui::heading(t.un_title);
    ui::line("");
    let size = sys::dir_size(&dir).saturating_sub(sys::dir_size(&dir.join("output")));
    ui::para(&t.un_body.replace("{size}", &ui::bytes(size)).replace("{dir}", &dir.display().to_string()));
    if !args.yes && !ui::ask_yes(t.un_confirm, false) {
        ui::line(&format!("\n  {}", ui::paint(ui::SOFT, t.cancelled)));
        ui::wait_enter(t.press_close);
        return 0;
    }
    ui::line("");

    if sys::close_running_from(&dir) {
        thread::sleep(Duration::from_millis(800));
    }
    let live = ui::Live::start(t.un_busy);
    sys::remove_shortcuts(&[LNK_APP, LNK_ENGINE]);
    sys::reg_delete();
    for sub in ["worker", "models", "tools"] {
        remove_tree(&dir.join(sub));
    }
    for f in [APP_EXE, "setup.bat", "setup-log.txt"] {
        let _ = fs::remove_file(dir.join(f));
    }
    let _ = fs::remove_dir(dir.join("output")); // only when empty
    live.stop();

    ui::line(&format!("  {} {}", ui::paint(ui::OK, "✓"), ui::bold(ui::FG, t.un_done)));
    if dir.join("output").exists() {
        ui::line(&format!(
            "    {}",
            ui::paint(ui::MUTED, &t.un_kept.replace("{dir}", &dir.join("output").display().to_string()))
        ));
    }
    if !args.yes {
        ui::wait_enter(t.press_close);
    }

    // The running uninstaller can't delete itself: hand that to a detached cmd.
    let un = dir.join(UNINSTALLER);
    if me.as_ref().is_some_and(|m| same_file(m, &un)) {
        let _ = Command::new("cmd")
            .raw_arg(format!(
                "/d /c ping -n 3 127.0.0.1 >nul & del /f /q \"{}\" & rmdir \"{}\"",
                un.display(),
                dir.display()
            ))
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .creation_flags(sys::DETACHED_PROCESS)
            .spawn();
    } else {
        let _ = fs::remove_file(&un);
        let _ = fs::remove_dir(&dir);
    }
    0
}

fn remove_tree(p: &Path) {
    if p.exists() && fs::remove_dir_all(p).is_err() {
        sys::quiet("cmd", &["/d", "/c", "rmdir", "/s", "/q", &p.display().to_string()]);
    }
}
