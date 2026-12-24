@echo off
chcp 65001 >nul 2>&1
setlocal
title UTWO UVR Studio - Universal GPU Setup (NVIDIA CUDA / AMD ^& Intel DirectML / CPU)

:: Capture install directory BEFORE enabling delayed expansion so paths containing "!" stay intact
set "APP_DIR=%~dp0"
cd /d "%APP_DIR%"

:: /silent = called by the installer: no pause, exit code tells the result
set "SILENT=0"
if /i "%~1"=="/silent" set "SILENT=1"

setlocal enabledelayedexpansion

echo ==================================================================
echo   UTWO UVR Studio - Automatic GPU and Acceleration Setup
echo ==================================================================
echo.

:: Prefer the uv bundled with the installer, then one on PATH, then install it
set "UV=!APP_DIR!tools\uv.exe"
if not exist "!UV!" (
    set "UV=uv"
    where uv >nul 2>&1
    if !ERRORLEVEL! NEQ 0 (
        echo [!] Installing uv package manager...
        powershell -NoProfile -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
        set "PATH=%USERPROFILE%\.local\bin;!PATH!"
    )
)
set "VIRTUAL_ENV="
set "PYTHONHOME="
set "PYTHONPATH="
set "UV_PROJECT_ENVIRONMENT="
set "PYTHONUTF8=1"
set "PYTHONNOUSERSITE=1"
set "UV_LINK_MODE=copy"
set "UV_NO_PROGRESS=1"
set "UV_NATIVE_TLS=true"

:: Keep pristine copies of CUDA project + lockfile so re-running setup can switch backends safely
if not exist "!APP_DIR!worker\pyproject-cuda.toml" (
    if exist "!APP_DIR!worker\pyproject.toml" copy /Y "!APP_DIR!worker\pyproject.toml" "!APP_DIR!worker\pyproject-cuda.toml" >nul
)
if not exist "!APP_DIR!worker\uv-cuda.lock" (
    if exist "!APP_DIR!worker\uv.lock" copy /Y "!APP_DIR!worker\uv.lock" "!APP_DIR!worker\uv-cuda.lock" >nul
)

:: Locate nvidia-smi (PATH, System32, or NVIDIA NVSMI folder)
set "NSMI="
where nvidia-smi >nul 2>&1
if !ERRORLEVEL! EQU 0 (
    set "NSMI=nvidia-smi"
) else if exist "%SystemRoot%\System32\nvidia-smi.exe" (
    set "NSMI=%SystemRoot%\System32\nvidia-smi.exe"
) else if exist "%ProgramFiles%\NVIDIA Corporation\NVSMI\nvidia-smi.exe" (
    set "NSMI=%ProgramFiles%\NVIDIA Corporation\NVSMI\nvidia-smi.exe"
)

:: Detect NVIDIA GPU, compute capability (>= 7.5 = Turing/Ampere/Ada/Blackwell), and driver (>= 528 for CUDA 12)
set "BACKEND=directml"
set "GPU_NAME=DirectX 12 GPU / CPU"
set "DRV_VER="
set "OLD_DRIVER=0"

if defined NSMI (
    for /f "usebackq tokens=1,2,3 delims=," %%A in (`"!NSMI!" --query-gpu=name^,compute_cap^,driver_version --format=csv^,noheader 2^>nul`) do (
        set "CAND_NAME=%%A"
        set "CC=%%B"
        set "DRV=%%C"
        set "CC=!CC: =!"
        set "DRV=!DRV: =!"
        echo !CC!| findstr /r "^[0-9][0-9]*\.[0-9][0-9]*$" >nul 2>&1
        if !ERRORLEVEL! EQU 0 (
            set "GPU_NAME=!CAND_NAME!"
            set "DRV_VER=!DRV!"
            for /f "tokens=1,2 delims=." %%M in ("!CC!") do (
                set /a "CC_NUM=%%M*10+%%N"
            )
            set "DRV_MAJOR=0"
            echo !DRV!| findstr /r "^[0-9][0-9]*\." >nul 2>&1
            if !ERRORLEVEL! EQU 0 (
                for /f "tokens=1 delims=." %%D in ("!DRV!") do set /a "DRV_MAJOR=%%D"
            )
            if !CC_NUM! GEQ 75 (
                if !DRV_MAJOR! EQU 0 (
                    set "BACKEND=cuda128"
                ) else if !DRV_MAJOR! GEQ 528 (
                    set "BACKEND=cuda128"
                ) else (
                    set "OLD_DRIVER=1"
                )
            )
        )
    )
)

echo [*] Detected GPU: !GPU_NAME!
if defined DRV_VER echo [*] NVIDIA Driver: !DRV_VER!
if "!OLD_DRIVER!"=="1" (
    echo [!] Your NVIDIA driver ^(!DRV_VER!^) is too old for CUDA 12.8 ^(needs 528.33+, recommended 572+^).
    echo [!] Update your NVIDIA driver, then re-run setup for full RTX acceleration. Falling back to DirectML/CPU for now.
)
echo [*] Selected Acceleration Backend: !BACKEND!
echo.

set "RC=0"
if /i "!BACKEND!"=="cuda128" (
    echo [*] Installing Python 3.11 + PyTorch CUDA 12.8 ^(RTX 20/30/40/50 Series^)...
    copy /Y "!APP_DIR!worker\pyproject-cuda.toml" "!APP_DIR!worker\pyproject.toml" >nul
    if exist "!APP_DIR!worker\uv-cuda.lock" copy /Y "!APP_DIR!worker\uv-cuda.lock" "!APP_DIR!worker\uv.lock" >nul
    "!UV!" sync --directory "!APP_DIR!worker" --python 3.11 --managed-python
    set "RC=!ERRORLEVEL!"
) else (
    echo [*] Installing Python 3.10 + DirectML ^(AMD Radeon / Intel Arc / GTX 10xx / CPU^)...
    copy /Y "!APP_DIR!worker\pyproject-directml.toml" "!APP_DIR!worker\pyproject.toml" >nul
    if exist "!APP_DIR!worker\uv.lock" del /f /q "!APP_DIR!worker\uv.lock" >nul 2>&1
    "!UV!" sync --directory "!APP_DIR!worker" --python 3.10 --managed-python --prerelease=if-necessary-or-explicit
    set "RC=!ERRORLEVEL!"
    if !RC! EQU 0 (
        "!APP_DIR!worker\.venv\Scripts\python.exe" -c "import torch, audio_separator, soundfile, imageio_ffmpeg" >nul 2>&1
        set "RC=!ERRORLEVEL!"
    )
    if !RC! NEQ 0 (
        echo [!] DirectML setup encountered an issue, falling back to optimized CPU runtime...
        "!UV!" venv "!APP_DIR!worker\.venv" --python 3.11 --managed-python --clear
        "!UV!" pip install --python "!APP_DIR!worker\.venv\Scripts\python.exe" "audio-separator[cpu]>=0.30.0" "torch>=2.5.0" "torchaudio>=2.5.0" "imageio-ffmpeg>=0.6.0" "soundfile>=0.13.0" "onnxruntime>=1.20.0"
        set "RC=!ERRORLEVEL!"
    )
)

:: Final smoke test so broken installs (e.g. missing VC++ Redistributable) are caught immediately
if !RC! EQU 0 (
    echo [*] Verifying AI runtime...
    "!APP_DIR!worker\.venv\Scripts\python.exe" -c "import torch, audio_separator, soundfile, imageio_ffmpeg; print('[OK] Verified torch', torch.__version__, 'cuda:', torch.cuda.is_available())"
    set "RC=!ERRORLEVEL!"
    if !RC! NEQ 0 (
        if not exist "%SystemRoot%\System32\vcruntime140_1.dll" (
            echo [!] Missing Microsoft Visual C++ 2015-2022 Redistributable ^(x64^).
            echo [!] Download: https://aka.ms/vs/17/release/vc_redist.x64.exe
        )
    )
)

echo.
if !RC! EQU 0 (
    echo [OK] Setup complete! Open "UTWO UVR Studio" to start.
) else (
    echo [ERROR] Setup failed. Please check internet connection, Visual C++ Redistributable, or GPU driver.
)
if "!SILENT!"=="0" pause
exit /b !RC!
