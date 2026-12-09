//! Small Win32 helpers: console setup, language, disk space, registry, processes.

use std::os::windows::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use windows_sys::Win32::Globalization::{GetUserDefaultLCID, GetUserDefaultUILanguage, GetUserGeoID, GEOCLASS_NATION};
use windows_sys::Win32::Storage::FileSystem::GetDiskFreeSpaceExW;
use windows_sys::Win32::System::Console::{
    GetConsoleMode, GetConsoleScreenBufferInfo, GetStdHandle, SetConsoleCP, SetConsoleMode,
    SetConsoleOutputCP, SetConsoleTitleW, CONSOLE_SCREEN_BUFFER_INFO,
    ENABLE_PROCESSED_OUTPUT, ENABLE_VIRTUAL_TERMINAL_PROCESSING, STD_OUTPUT_HANDLE,
};
use windows_sys::Win32::System::Registry::{
    RegDeleteTreeW, RegGetValueW, RegSetKeyValueW, HKEY_CURRENT_USER, REG_DWORD, REG_SZ,
    RRF_RT_REG_SZ,
};

pub const CREATE_NO_WINDOW: u32 = 0x0800_0000;
pub const DETACHED_PROCESS: u32 = 0x0000_0008;
pub const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;

pub const UNINSTALL_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\UTWOUVRStudio";

fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

pub fn init_console(title: &str) {
    unsafe {
        SetConsoleOutputCP(65001);
        SetConsoleCP(65001);
        let h = GetStdHandle(STD_OUTPUT_HANDLE);
        let mut mode = 0;
        if GetConsoleMode(h, &mut mode) != 0 {
            SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING | ENABLE_PROCESSED_OUTPUT);
        }
        SetConsoleTitleW(wide(title).as_ptr());
    }
}

pub fn term_width() -> usize {
    unsafe {
        let mut info: CONSOLE_SCREEN_BUFFER_INFO = std::mem::zeroed();
        if GetConsoleScreenBufferInfo(GetStdHandle(STD_OUTPUT_HANDLE), &mut info) != 0 {
            return (info.srWindow.Right - info.srWindow.Left + 1).max(40) as usize;
        }
    }
    100
}

pub fn windows_is_thai() -> bool {
    // UI language, regional format or home location set to Thai / Thailand
    unsafe {
        GetUserDefaultUILanguage() & 0x3ff == 0x1e
            || GetUserDefaultLCID() & 0x3ff == 0x1e
            || GetUserGeoID(GEOCLASS_NATION) == 227
    }
}

/// Free bytes on the drive that holds `p` (walks up to an existing folder).
pub fn free_space(p: &Path) -> Option<u64> {
    let mut cur = Some(p);
    while let Some(c) = cur {
        if c.exists() {
            let mut free = 0u64;
            let ok = unsafe {
                GetDiskFreeSpaceExW(
                    wide(&c.to_string_lossy()).as_ptr(),
                    &mut free,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            };
            return (ok != 0).then_some(free);
        }
        cur = c.parent();
    }
    None
}

pub fn reg_set_str(name: &str, value: &str) {
    let data = wide(value);
    unsafe {
        RegSetKeyValueW(
            HKEY_CURRENT_USER,
            wide(UNINSTALL_KEY).as_ptr(),
            wide(name).as_ptr(),
            REG_SZ,
            data.as_ptr().cast(),
            (data.len() * 2) as u32,
        );
    }
}

pub fn reg_set_dword(name: &str, value: u32) {
    unsafe {
        RegSetKeyValueW(
            HKEY_CURRENT_USER,
            wide(UNINSTALL_KEY).as_ptr(),
            wide(name).as_ptr(),
            REG_DWORD,
            (&value as *const u32).cast(),
            4,
        );
    }
}

pub fn reg_get_str(name: &str) -> Option<String> {
    let mut buf = vec![0u16; 1024];
    let mut len = (buf.len() * 2) as u32;
    let rc = unsafe {
        RegGetValueW(
            HKEY_CURRENT_USER,
            wide(UNINSTALL_KEY).as_ptr(),
            wide(name).as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buf.as_mut_ptr().cast(),
            &mut len,
        )
    };
    if rc != 0 {
        return None;
    }
    let n = (len as usize / 2).saturating_sub(1);
    Some(String::from_utf16_lossy(&buf[..n]))
}

pub fn reg_delete() {
    unsafe {
        RegDeleteTreeW(HKEY_CURRENT_USER, wide(UNINSTALL_KEY).as_ptr());
    }
}

/// Run a command hidden and return trimmed stdout (None if it failed).
pub fn capture(exe: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(exe)
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .output()
        .ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Run a command hidden, ignore the result.
pub fn quiet(exe: &str, args: &[&str]) {
    let _ = Command::new(exe)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .status();
}

/// Stop the app (and its Python worker) only when it runs from `dir`.
/// Returns true if something had to be closed.
pub fn close_running_from(dir: &Path) -> bool {
    let script = "$d=(Resolve-Path -LiteralPath $env:D -EA 0).Path; if(-not $d){exit 0};        $p=Get-Process -EA 0 | ?{ $_.Id -ne [int]$env:SELF -and $_.Path -and $_.Path.StartsWith($d + '\', 'OrdinalIgnoreCase') };        if($p){ $p | Stop-Process -Force -EA 0; Write-Output 'closed' }";
    let out = Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script])
        .env("D", dir)
        .env("SELF", std::process::id().to_string())
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .output();
    out.map(|o| String::from_utf8_lossy(&o.stdout).contains("closed")).unwrap_or(false)
}

/// Create or remove .lnk shortcuts through WScript.Shell (values go via env vars, no quoting).
pub fn shortcut(folder: &str, name: &str, target: &Path, icon: &Path, workdir: &Path, desc: &str) -> bool {
    let script = "$d=[Environment]::GetFolderPath($env:F);\
        $s=(New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $d $env:N));\
        $s.TargetPath=$env:T;$s.WorkingDirectory=$env:W;$s.IconLocation=$env:I;$s.Description=$env:D;$s.Save()";
    Command::new("powershell")
        .args(["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script])
        .env("F", folder)
        .env("N", format!("{name}.lnk"))
        .env("T", target)
        .env("W", workdir)
        .env("I", format!("{},0", icon.display()))
        .env("D", desc)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

pub fn remove_shortcuts(names: &[&str]) {
    let list = names.iter().map(|n| format!("'{}.lnk'", n.replace('\'', "''"))).collect::<Vec<_>>().join(",");
    let script = format!(
        "foreach($f in 'Programs','Desktop'){{$d=[Environment]::GetFolderPath($f);\
         foreach($n in @({list})){{Remove-Item -LiteralPath (Join-Path $d $n) -Force -ErrorAction SilentlyContinue}}}}"
    );
    quiet("powershell", &["-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", &script]);
}

pub fn local_app_data() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"C:\Users\Public"))
}

pub fn dir_size(p: &Path) -> u64 {
    let mut total = 0;
    let mut stack = vec![p.to_path_buf()];
    while let Some(d) = stack.pop() {
        if let Ok(rd) = std::fs::read_dir(&d) {
            for e in rd.flatten() {
                match e.file_type() {
                    Ok(t) if t.is_dir() => stack.push(e.path()),
                    Ok(_) => total += e.metadata().map(|m| m.len()).unwrap_or(0),
                    Err(_) => {}
                }
            }
        }
    }
    total
}
