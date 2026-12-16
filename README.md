# UTWO UVR Studio

Local high-speed AI audio stem separator built with **Rust (Tauri 2 + Native Audio DSP + C++ ONNX Runtime FFI)** and an isolated **CUDA GPU SOTA Worker** (`BS-RoFormer`, `Mel-Band RoFormer`, `BS-RoFormer SW`, `HTDemucs_ft`).

## Included SOTA Models
- **Vocal / Instrumental (Best):** `model_bs_roformer_ep_317_sdr_12.9755.ckpt` (BS-RoFormer ViperX, SDR 12.97)
- **Vocal / Instrumental (Ultra Clean):** `vocals_mel_band_roformer.ckpt` (Mel-Band RoFormer)
- **6 Stems (Best):** `BS-Roformer-SW.ckpt` (Vocals, Bass, Drums, Guitar, Piano, Other)
- **4 Stems (Fast):** `htdemucs_ft.yaml` (Vocals, Drums, Bass, Other)
- **6 Stems (Fast):** `htdemucs_6s.yaml`

*(Models download automatically into `models/` on first run and stay cached locally.)*

## Launch
Double-click `launch.bat` or run `src-tauri\target\release\utwo-uvr.exe`.

## Keyboard Shortcuts
- `Space` — Play / Pause
- `O` — A/B compare Separated Stems vs Original Mix
- `1`–`6` — Solo Stem 1–6
- `R` — Reset all stem faders

## Build the installer
```powershell
powershell -ExecutionPolicy Bypass -File build-setup.ps1
```
Produces `dist\UTWO-UVR-Studio-Setup-<version>.exe`, a rustup-style console installer (source in `installer/`):
- Embeds the app, the worker sources, `setup.bat` and `uv.exe` (~20 MB). Needs `uv` on PATH when building.
- Installs per-user to `%LOCALAPPDATA%\Programs\UTWO UVR Studio` (no admin), then runs `setup.bat /silent` to set up the AI engine for the detected GPU (CUDA 12.8 or DirectML/CPU). Models still download on first use.
- Adds Start menu shortcuts (app + "Set up AI engine") and an entry in Settings › Apps that runs `uninstall.exe`.
- Flags: `-y` (no questions), `--dir <path>`, `--no-engine`, `--no-desktop`, `--lang th|en`, `--update`, `--relaunch`, `--uninstall`.

## Auto-Update & Releasing a New Version
Installed copies check GitHub Releases (`ArmZOfficial/UVR-STUDIO`) automatically in the background, download & SHA-256 verify the new installer, and show an **"Update ready"** button in the top bar (and in the `⋯` menu). Clicking **Restart to update** runs the installer silently (`--update`), skips reinstalling Python if dependencies haven't changed, and relaunches the updated app.

To bump the version, rebuild the installer, push the tag, and publish a GitHub Release in one command:
```powershell
powershell -ExecutionPolicy Bypass -File release.ps1 -Bump patch -Notes "- Describe changes here"
```
*(Or specify `-Version 0.2.0`, `-Draft`, `-DryRun`, `-NotesFile notes.md`.)*
