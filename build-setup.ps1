# Build UTWO UVR Studio and package the rustup-style installer.
#   powershell -ExecutionPolicy Bypass -File build-setup.ps1
# Output: dist\UTWO-UVR-Studio-Setup-<version>.exe
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot

if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
    $cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
    if (Test-Path (Join-Path $cargoBin "cargo.exe")) {
        $env:PATH = "$cargoBin;$env:PATH"
    }
}
if (-not $env:RUSTUP_TOOLCHAIN -and (Get-Command rustup -ErrorAction SilentlyContinue)) {
    $toolchains = & rustup toolchain list 2>$null
    if ($toolchains -match 'stable-x86_64-pc-windows-msvc') {
        $env:RUSTUP_TOOLCHAIN = "stable-x86_64-pc-windows-msvc"
    }
}

Write-Host "==> Building app (release, production frontend)" -ForegroundColor White
cargo build --release --features tauri/custom-protocol --manifest-path "$root\src-tauri\Cargo.toml"
if ($LASTEXITCODE -ne 0) { throw "app build failed" }
Copy-Item "$root\src-tauri\target\release\utwo-uvr.exe" "$root\UTWO UVR Studio.exe" -Force

Write-Host "==> Building installer (embeds app + worker + uv.exe)" -ForegroundColor White
Push-Location "$root\installer"
try {
    cargo build --release
    if ($LASTEXITCODE -ne 0) { throw "installer build failed" }
} finally {
    Pop-Location
}

$version = (Get-Content "$root\src-tauri\tauri.conf.json" -Raw | ConvertFrom-Json).version
New-Item -ItemType Directory -Force "$root\dist" | Out-Null
$out = "$root\dist\UTWO-UVR-Studio-Setup-$version.exe"
Copy-Item "$root\installer\target\release\UTWO-UVR-Studio-Setup.exe" $out -Force
$mb = [math]::Round((Get-Item $out).Length / 1MB, 1)
Write-Host "==> $out ($mb MB)" -ForegroundColor Green
