@echo off
title UTWO UVR Studio
cd /d "%~dp0"
if exist "src-tauri\target\release\utwo-uvr.exe" (
    start "" "src-tauri\target\release\utwo-uvr.exe"
) else (
    echo Release binary not built yet. Building...
    cargo build --release --manifest-path "src-tauri\Cargo.toml"
    if %ERRORLEVEL% EQU 0 (
        start "" "src-tauri\target\release\utwo-uvr.exe"
    ) else (
        pause
    )
)
