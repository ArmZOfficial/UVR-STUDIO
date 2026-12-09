@echo off
setlocal enabledelayedexpansion
title UTWO UVR Studio - Universal GPU Setup (NVIDIA CUDA / AMD ^& Intel DirectML / CPU)
cd /d "%~dp0"

:: /silent = called by the installer: no pause, exit code tells the result
set "SILENT=0"
if /i "%~1"=="/silent" set "SILENT=1"

echo ==================================================================
echo   UTWO UVR Studio - Automatic GPU and Acceleration Setup
echo ==================================================================
echo.

:: Prefer the uv bundled with the installer, then one on PATH, then install it
set "UV=%~dp0tools\uv.exe"
if not exist "!UV!" (
    set "UV=uv"
    where uv >nul 2>&1
    if !ERRORLEVEL! NEQ 0 (
        echo [!] Installing uv package manager...
        powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
        set "PATH=%USERPROFILE%\.local\bin;!PATH!"
    )
)
set "UV_LINK_MODE=copy"
set "UV_NO_PROGRESS=1"

:: Keep a pristine copy of the CUDA project so re-running setup can switch backends
if not exist "%~dp0worker\pyproject-cuda.toml" copy /Y "%~dp0worker\pyproject.toml" "%~dp0worker\pyproject-cuda.toml" >nul

:: Detect NVIDIA GPU and compute capability (>= 7.5 = Turing/Ampere/Ada/Blackwell -> CUDA 12.8)
set "BACKEND=directml"
set "GPU_NAME=DirectX 12 GPU / CPU"

for /f "usebackq tokens=1,2 delims=," %%A in (`nvidia-smi --query-gpu=name^,compute_cap --format=csv^,noheader 2^>nul`) do (
    set "GPU_NAME=%%A"
    set "CC=%%B"
    set "CC=!CC: =!"
    for /f "tokens=1,2 delims=." %%M in ("!CC!") do (
        set /a "CC_NUM=%%M*10+%%N"
        if !CC_NUM! GEQ 75 (
            set "BACKEND=cuda128"
        )
    )
)

echo [*] Detected GPU: !GPU_NAME!
echo [*] Selected Acceleration Backend: !BACKEND!
echo.

set "RC=0"
if /i "!BACKEND!"=="cuda128" (
    echo [*] Installing Python 3.11 + PyTorch CUDA 12.8 ^(RTX 20/30/40/50 Series^)...
    copy /Y "%~dp0worker\pyproject-cuda.toml" "%~dp0worker\pyproject.toml" >nul
    "!UV!" sync --directory "%~dp0worker" --python 3.11
    set "RC=!ERRORLEVEL!"
) else (
    echo [*] Installing Python 3.10 + DirectML ^(AMD Radeon / Intel Arc / GTX 10xx / CPU^)...
    copy /Y "%~dp0worker\pyproject-directml.toml" "%~dp0worker\pyproject.toml" >nul
    "!UV!" sync --directory "%~dp0worker" --python 3.10
    set "RC=!ERRORLEVEL!"
    if !RC! NEQ 0 (
        echo [!] DirectML sync encountered an issue, falling back to optimized CPU runtime...
        "!UV!" venv "%~dp0worker\.venv" --python 3.11 --clear
        "!UV!" pip install --python "%~dp0worker\.venv\Scripts\python.exe" "audio-separator[cpu]>=0.30.0" "imageio-ffmpeg>=0.6.0" "soundfile>=0.13.0" "onnxruntime>=1.20.0"
        set "RC=!ERRORLEVEL!"
    )
)

echo.
if !RC! EQU 0 (
    echo [OK] Setup complete! Open "UTWO UVR Studio" to start.
) else (
    echo [ERROR] Setup failed. Please check internet connection or GPU driver.
)
if "!SILENT!"=="0" pause
exit /b !RC!
