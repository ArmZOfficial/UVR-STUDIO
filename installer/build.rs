//! Packs the app + worker sources + uv.exe into one deflate stream that main.rs
//! embeds with include_bytes!, and compiles the exe icon / version / manifest.
//!
//! Payload record: [u16 path len][path utf-8][u64 size][bytes] ... repeated.

use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

fn find_uv() -> PathBuf {
    if let Ok(p) = env::var("UV_EXE") {
        return PathBuf::from(p);
    }
    for dir in env::split_paths(&env::var_os("PATH").unwrap_or_default()) {
        let c = dir.join("uv.exe");
        if c.is_file() {
            return c;
        }
    }
    panic!("uv.exe not found: put it on PATH or set UV_EXE");
}

fn app_version(root: &Path) -> String {
    let conf = fs::read_to_string(root.join("src-tauri").join("tauri.conf.json")).unwrap();
    let i = conf.find("\"version\"").expect("version in tauri.conf.json");
    let rest = &conf[i + 9..];
    let start = rest.find('"').unwrap() + 1;
    let end = rest[start..].find('"').unwrap() + start;
    rest[start..end].to_string()
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let root = manifest.parent().unwrap().to_path_buf();
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());

    let app_exe = root.join("src-tauri").join("target").join("release").join("utwo-uvr.exe");
    assert!(
        app_exe.is_file(),
        "{} missing: run `cargo build --release --features tauri/custom-protocol` in src-tauri first",
        app_exe.display()
    );

    // (path inside install dir, source file)
    let files: Vec<(&str, PathBuf)> = vec![
        ("UTWO UVR Studio.exe", app_exe),
        ("setup.bat", root.join("setup.bat")),
        ("worker/worker.py", root.join("worker").join("worker.py")),
        ("worker/music_analysis.py", root.join("worker").join("music_analysis.py")),
        ("worker/pyproject.toml", root.join("worker").join("pyproject.toml")),
        ("worker/pyproject-cuda.toml", root.join("worker").join("pyproject.toml")),
        ("worker/pyproject-directml.toml", root.join("worker").join("pyproject-directml.toml")),
        ("worker/uv.lock", root.join("worker").join("uv.lock")),
        ("worker/uv-cuda.lock", root.join("worker").join("uv.lock")),
        ("tools/uv.exe", find_uv()),
    ];

    let mut total: u64 = 0;
    let gz = fs::File::create(out.join("payload.deflate")).unwrap();
    let mut enc = flate2::write::DeflateEncoder::new(std::io::BufWriter::new(gz), flate2::Compression::best());
    for (name, src) in &files {
        println!("cargo:rerun-if-changed={}", src.display());
        let data = fs::read(src).unwrap_or_else(|e| panic!("read {}: {e}", src.display()));
        enc.write_all(&(name.len() as u16).to_le_bytes()).unwrap();
        enc.write_all(name.as_bytes()).unwrap();
        enc.write_all(&(data.len() as u64).to_le_bytes()).unwrap();
        enc.write_all(&data).unwrap();
        total += data.len() as u64;
    }
    enc.finish().unwrap().flush().unwrap();

    let version = app_version(&root);
    println!("cargo:rustc-env=PAYLOAD_TOTAL={total}");
    println!("cargo:rustc-env=PAYLOAD_FILES={}", files.len());
    println!("cargo:rustc-env=APP_VERSION={version}");
    println!("cargo:rerun-if-changed={}", root.join("src-tauri").join("tauri.conf.json").display());
    println!("cargo:rerun-if-env-changed=UV_EXE");

    // Windows resources: icon, version info, manifest (asInvoker + UTF-8 code page)
    let icon = root.join("src-tauri").join("icons").join("icon.ico");
    let man = manifest.join("setup.manifest");
    println!("cargo:rerun-if-changed={}", man.display());
    let esc = |p: &Path| p.display().to_string().replace('\\', "\\\\");
    let v: Vec<u16> = version.split('.').map(|s| s.parse().unwrap_or(0)).collect();
    let (a, b, c) = (v.first().copied().unwrap_or(0), v.get(1).copied().unwrap_or(0), v.get(2).copied().unwrap_or(0));
    let rc = format!(
        r#"#pragma code_page(65001)
1 ICON "{icon}"
1 24 "{man}"
1 VERSIONINFO
FILEVERSION {a},{b},{c},0
PRODUCTVERSION {a},{b},{c},0
FILEOS 0x40004
FILETYPE 0x1
BEGIN
  BLOCK "StringFileInfo"
  BEGIN
    BLOCK "040904B0"
    BEGIN
      VALUE "CompanyName", "UTWO"
      VALUE "FileDescription", "UTWO UVR Studio Setup"
      VALUE "FileVersion", "{version}"
      VALUE "ProductName", "UTWO UVR Studio"
      VALUE "ProductVersion", "{version}"
      VALUE "OriginalFilename", "UTWO-UVR-Studio-Setup.exe"
    END
  END
  BLOCK "VarFileInfo"
  BEGIN
    VALUE "Translation", 0x409, 1200
  END
END
"#,
        icon = esc(&icon),
        man = esc(&man),
    );
    let rc_path = out.join("setup.rc");
    fs::write(&rc_path, rc).unwrap();
    embed_resource::compile(&rc_path, embed_resource::NONE).manifest_required().unwrap();
}
