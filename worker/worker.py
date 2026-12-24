"""
UTWO UVR Studio — Persistent CUDA Audio Separation Worker
Communicates with the Rust desktop host over JSON Lines (stdin -> stdout).
All third-party logs are redirected to stderr so stdout stays strictly valid JSON.
"""

from __future__ import annotations

import faulthandler
import gc
import importlib.metadata
import inspect
import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any

# The host speaks UTF-8 on every pipe. Windows would otherwise decode stdin with the ANSI
# code page (cp874 / cp1252), garbling Thai file paths; stderr must never raise on odd text.
if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace", line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace", line_buffering=True)

_STDOUT_LOCK = threading.Lock()
_REAL_STDERR = sys.stderr

# Duplicate OS fd 1 for JSON-lines IPC and redirect fd 1 -> fd 2 so native C/C++ DLLs
# (PyTorch, cuDNN, ONNX Runtime, DirectML) writing to C stdout can never corrupt IPC JSON.
try:
    _REAL_STDOUT_FD = os.dup(1)
    os.dup2(2, 1)
    _REAL_STDOUT = os.fdopen(_REAL_STDOUT_FD, "w", encoding="utf-8", errors="backslashreplace", buffering=1)
except OSError:
    _REAL_STDOUT = sys.stdout

_ACTIVE_REQ_ID: int | None = None
_ACTIVE_STAGE: str = "separating"
_ACTIVE_DEVICE_LABEL: str = "GPU"
_PROGRESS_RANGE: tuple[float, float] = (0.0, 100.0)


def _scale_progress(raw_pct: float) -> float:
    lo, hi = _PROGRESS_RANGE
    return round(lo + (hi - lo) * max(0.0, min(100.0, raw_pct)) / 100.0, 1)


class _TqdmProgressStderr:
    """Forwards stderr normally while translating tqdm percentage updates into live UI progress events."""

    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped
        self._last_emit = 0.0

    def write(self, data: str) -> int:
        res = self._wrapped.write(data)
        req_id = _ACTIVE_REQ_ID
        if req_id is not None and "%" in data:
            now = time.monotonic()
            if (now - self._last_emit) >= 0.25:
                m = re.search(r"(\d{1,3})%\|[^|]*\|\s*([^\r\n]+)", data)
                if m:
                    raw_pct = float(m.group(1))
                    detail = m.group(2).strip()
                    stage = "downloading" if ("iB/s" in detail or "B/s" in detail) else _ACTIVE_STAGE
                    pct = raw_pct if stage == "downloading" else _scale_progress(raw_pct)
                    self._last_emit = now
                    emit(
                        {
                            "type": "progress",
                            "id": req_id,
                            "stage": stage,
                            "percent": pct,
                            "message": f"{'Downloading model' if stage == 'downloading' else f'Separating on {_ACTIVE_DEVICE_LABEL}'}: {detail[:120]}",
                        }
                    )
        return res

    def flush(self) -> None:
        self._wrapped.flush()

    def isatty(self) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


# Dump a Python stack on native crashes (CUDA/cuDNN access violations etc.) so the host can report them.
faulthandler.enable(file=_REAL_STDERR, all_threads=True)

# Set by the host after a crash: plain FP32, no cuDNN autotune / TF32 / forced attention kernels.
SAFE_GPU = os.environ.get("UTWO_SAFE_GPU") == "1"

# Ensure unsupported Apple Silicon MPS ops (e.g. complex STFT/iSTFT) fall back cleanly to CPU.
if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

sys.stderr = _TqdmProgressStderr(_REAL_STDERR)
# Redirect default stdout to stderr so print() inside libraries never corrupts JSON IPC
sys.stdout = sys.stderr


def emit(payload: dict[str, Any]) -> None:
    line = json.dumps(payload, ensure_ascii=False)
    with _STDOUT_LOCK:
        _REAL_STDOUT.write(line + "\n")
        _REAL_STDOUT.flush()


def setup_portable_ffmpeg() -> str | None:
    """Expose imageio-ffmpeg's bundled binary as ffmpeg(.exe) in worker/bin."""
    try:
        import imageio_ffmpeg

        src = Path(imageio_ffmpeg.get_ffmpeg_exe())
        exe_name = "ffmpeg.exe" if sys.platform == "win32" else "ffmpeg"
        exe_suffix = ".exe" if sys.platform == "win32" else ""
        bin_dir = Path(__file__).resolve().parent / "bin"
        dst = bin_dir / exe_name
        try:
            bin_dir.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                # Copy atomically so concurrent startups or antivirus scans never leave a partial binary
                fd, tmp_name = tempfile.mkstemp(prefix=".ffmpeg.", suffix=exe_suffix, dir=str(bin_dir))
                os.close(fd)
                tmp = Path(tmp_name)
                try:
                    shutil.copy2(src, tmp)
                    if sys.platform != "win32":
                        os.chmod(tmp, 0o755)
                    os.replace(tmp, dst)
                except Exception:
                    tmp.unlink(missing_ok=True)
                    raise
            if sys.platform != "win32":
                try:
                    os.chmod(dst, 0o755)
                except OSError:
                    pass
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
            os.environ["FFMPEG_BINARY"] = str(dst)
            return str(dst)
        except OSError:
            # Read-only install directory (e.g. Program Files / .app bundle): fall back to a writable temp dir
            fallback_dir = Path(tempfile.gettempdir()) / "utwo-uvr-bin"
            fallback_dir.mkdir(parents=True, exist_ok=True)
            fallback_dst = fallback_dir / exe_name
            if not fallback_dst.exists() or fallback_dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, fallback_dst)
            if sys.platform != "win32":
                try:
                    os.chmod(fallback_dst, 0o755)
                except OSError:
                    pass
            os.environ["PATH"] = str(fallback_dir) + os.pathsep + os.environ.get("PATH", "")
            os.environ["FFMPEG_BINARY"] = str(fallback_dst)
            return str(fallback_dst)
    except Exception as exc:
        sys.stderr.write(f"[worker] ffmpeg setup warning: {exc}\n")
        return None


FFMPEG_PATH = setup_portable_ffmpeg()

# Models that UVR Online (nextgen.uvronline.app) uses for "Music and vocals" but that
# audio-separator's registry does not ship. They are added to the registry at runtime and
# downloaded from the author's (Gabox) HuggingFace repo on first use.
_GABOX_HF = "https://huggingface.co/GaboxR67/MelBandRoformers/resolve/main/melbandroformers/instrumental"
CUSTOM_MODELS: dict[str, dict[str, Any]] = {
    # Site: "Mel-RoFormer by Gabox Fv7" (free default). Uploaded as Inst_GaboxFv7.ckpt, renamed Inst_GaboxV7.ckpt.
    "mel_band_roformer_inst_gabox_fv7.ckpt": {
        "friendly": "Roformer Model: MelBand Roformer | Inst Fv7 by Gabox",
        "ckpt_url": f"{_GABOX_HF}/Inst_GaboxV7.ckpt",
        "config": "config_mel_band_roformer_inst_gabox_fv7.yaml",
        "config_url": f"{_GABOX_HF}/inst_gabox.yaml",
        "config_replace": {},
    },
    # Site: "Mel-RoFormer by Gabox flowers v10" (premium default).
    "mel_band_roformer_inst_gabox_flowers_v10.ckpt": {
        "friendly": "Roformer Model: MelBand Roformer | Inst Flowers v10 by Gabox",
        "ckpt_url": f"{_GABOX_HF}/inst_gaboxFlowersV10.ckpt",
        "config": "config_mel_band_roformer_inst_gabox_flowers_v10.yaml",
        "config_url": f"{_GABOX_HF}/v10.yaml",
        # Stems are named other/vocals upstream; rename so outputs read (Instrumental)/(Vocals).
        "config_replace": {
            "  - other\n": "  - Instrumental\n",
            "  - vocals\n": "  - Vocals\n",
            "target_instrument: other": "target_instrument: Instrumental",
        },
    },
}


def _shim_old_torch() -> None:
    """Intel Macs stop at torch 2.2, which lacks two newer torch APIs audio-separator uses."""
    import torch

    if not hasattr(torch.compiler, "is_compiling"):
        torch.compiler.is_compiling = lambda: False  # the worker never uses torch.compile
    try:
        import torch.nn.attention  # noqa: F401
    except ModuleNotFoundError:
        import contextlib
        import types

        shim = types.ModuleType("torch.nn.attention")
        shim.SDPBackend = types.SimpleNamespace(
            FLASH_ATTENTION=0, EFFICIENT_ATTENTION=1, MATH=2, CUDNN_ATTENTION=3
        )
        # The backend choice only affects CUDA, which Intel Macs do not have.
        shim.sdpa_kernel = lambda _backends: contextlib.nullcontext()
        sys.modules["torch.nn.attention"] = shim


def _patch_audio_separator() -> None:
    """Runtime compatibility patches for upstream audio-separator edge cases on Windows."""
    import soundfile as sf
    from audio_separator.separator.common_separator import CommonSeparator

    _shim_old_torch()
    if getattr(CommonSeparator, "_utwo_patched", False):
        return

    # 1. Upstream audio-separator 0.49.x copies sf.info(input).subtype (e.g. 'MPEG_LAYER_III'
    #    for MP3, 'VORBIS'/'OPUS' for OGG, 'FLOAT'/'PCM_32' for 32-bit WAV) straight into
    #    sf.write(..., subtype=output_subtype), crashing whenever saving WAV or FLAC from
    #    lossy or incompatible-bit-depth sources. Normalize to a valid subtype for the target.
    #    Guarded with hasattr because older releases (e.g. 0.24.x on Intel macOS) do not define it.
    if hasattr(CommonSeparator, "write_audio_soundfile"):
        orig_write_sf = CommonSeparator.write_audio_soundfile

        def safe_write_audio_soundfile(self, stem_path: str, stem_source):  # type: ignore[no-untyped-def]
            fmt = Path(stem_path).suffix.lstrip(".").upper() or (self.output_format or "WAV").upper()
            try:
                valid = sf.available_subtypes(fmt)
            except Exception:
                valid = {}
            if valid:
                # Avoid 64-bit DOUBLE WAV which browsers/WebView2 cannot decode in Web Audio API
                acceptable = (
                    {k: v for k, v in valid.items() if k in ("PCM_16", "PCM_24", "PCM_32", "FLOAT")}
                    if fmt == "WAV"
                    else valid
                )
                if self.input_subtype not in acceptable:
                    if (self.input_bit_depth or 16) >= 24 and "PCM_24" in acceptable:
                        self.input_subtype = "PCM_24"
                    elif "PCM_16" in acceptable:
                        self.input_subtype = "PCM_16"
                    else:
                        self.input_subtype = next(iter(acceptable), None)
            return orig_write_sf(self, stem_path, stem_source)

        CommonSeparator.write_audio_soundfile = safe_write_audio_soundfile

    # 2. Prevent Windows MAX_PATH (260-char) crashes when long song titles + model names +
    #    atomic_output_path's temp suffix exceed 260 characters.
    if hasattr(CommonSeparator, "get_stem_output_path"):
        orig_get_path = CommonSeparator.get_stem_output_path

        def safe_get_stem_output_path(self, stem_name, custom_output_names):  # type: ignore[no-untyped-def]
            rel = orig_get_path(self, stem_name, custom_output_names)
            out_dir_str = str(self.output_dir or "")
            # atomic_output_path prepends "." and appends ".<8chars><ext>" (~18 chars)
            max_name = max(32, 232 - len(out_dir_str) - 18)
            if len(rel) > max_name:
                ext = Path(rel).suffix or f".{(self.output_format or 'wav').lower()}"
                stem_tag = f"_({self.sanitize_filename(stem_name)})"
                budget = max(8, max_name - len(stem_tag) - len(ext))
                base = self.sanitize_filename(self.audio_file_base or "track")[:budget].rstrip("_. ")
                if not base:
                    base = "track"
                rel = f"{base}{stem_tag}{ext}"
            return rel

        CommonSeparator.get_stem_output_path = safe_get_stem_output_path

    CommonSeparator._utwo_patched = True


def _build_separator(**kwargs: Any) -> Any:
    """Instantiate Separator while safely omitting kwargs unsupported by older releases."""
    from audio_separator.separator import Separator

    _patch_audio_separator()
    params = inspect.signature(Separator.__init__).parameters
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return Separator(**filtered)


def _register_custom_models() -> None:
    from audio_separator.separator import Separator

    if getattr(Separator, "_utwo_custom_models", False):
        return
    original = Separator.list_supported_model_files

    def patched(self):  # type: ignore[no-untyped-def]
        grouped = original(self)
        mdxc = grouped.setdefault("MDXC", {})
        for filename, info in CUSTOM_MODELS.items():
            mdxc[info["friendly"]] = {
                "filename": filename,
                "scores": {},
                "stems": [],
                "target_stem": None,
                "download_files": [filename, info["config"]],
            }
        return grouped

    Separator.list_supported_model_files = patched
    Separator._utwo_custom_models = True


def _download(url: str, dst: Path) -> None:
    import requests

    part = dst.with_name(f"{dst.name}.{os.getpid()}.part")
    try:
        with requests.get(
            url,
            stream=True,
            timeout=(30, 300),
            headers={"User-Agent": "UTWO-UVR-Studio/1.0"},
        ) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length") or 0)
            done = 0
            last_emit = 0.0
            with open(part, "wb") as out:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    out.write(chunk)
                    done += len(chunk)
                    req_id = _ACTIVE_REQ_ID
                    now = time.monotonic()
                    if req_id is not None and total > 0 and (now - last_emit) >= 0.25:
                        last_emit = now
                        pct = min(99.0, (done / total) * 100.0)
                        emit(
                            {
                                "type": "progress",
                                "id": req_id,
                                "stage": "downloading",
                                "percent": round(pct, 1),
                                "message": f"Downloading {dst.name}: {done // (1024 * 1024)}/{total // (1024 * 1024)} MB",
                            }
                        )
        os.replace(part, dst)
    finally:
        part.unlink(missing_ok=True)


def ensure_custom_model_files(models_dir: Path, model_names: list[str]) -> None:
    """Fetch custom checkpoints/configs from HuggingFace so audio-separator finds them cached."""
    for name in model_names:
        info = CUSTOM_MODELS.get(name)
        if info is None:
            continue
        cfg = models_dir / info["config"]
        if not cfg.exists():
            text = _download_text(info["config_url"])
            for old, new in info["config_replace"].items():
                text = text.replace(old, new)
            cfg.write_text(text, encoding="utf-8")
        ckpt = models_dir / name
        if not ckpt.exists():
            _download(info["ckpt_url"], ckpt)


def _download_text(url: str) -> str:
    import requests

    resp = requests.get(url, timeout=(30, 120), headers={"User-Agent": "UTWO-UVR-Studio/1.0"})
    resp.raise_for_status()
    return resp.text.replace("\r\n", "\n")

# Curated SOTA Presets (verified against audio-separator model registry at runtime)
CURATED_PRESETS = [
    {
        "id": "vocal_mel_gabox_fv7",
        "name": "Vocal / Inst — Mel-RoFormer Gabox Fv7",
        "short_tag": "Gabox Fv7",
        "category": "vocal_inst",
        "description": "Same default model as UVR Online (nextgen.uvronline.app) — full, clean instrumental",
        "model_filename": "mel_band_roformer_inst_gabox_fv7.ckpt",
        "stems": ["Vocals", "Instrumental"],
        "badge": "UVR ONLINE",
    },
    {
        "id": "vocal_fv7_harmo_becruily",
        "name": "Fv7 + Harmonies / Adlibs — Becruily Karaoke",
        "short_tag": "Fv7+Becruily",
        "category": "vocal_harmo",
        "description": "2-stage pipeline: Gabox Fv7 (Vocal/Inst) -> Mel-RoFormer Karaoke Becruily (Lead + Harmonies/Adlibs + Instrumental)",
        "model_filename": "chain:mel_band_roformer_inst_gabox_fv7.ckpt|mel_band_roformer_karaoke_becruily.ckpt",
        "stems": ["Lead Vocals", "Harmonies", "Instrumental"],
        "badge": "FV7 + ADLIBS PRO",
    },
    {
        "id": "vocal_fv7_harmo_gabox",
        "name": "Fv7 + Harmonies / Adlibs — Gabox Karaoke V2",
        "short_tag": "Fv7+GaboxV2",
        "category": "vocal_harmo",
        "description": "2-stage pipeline: Gabox Fv7 -> Gabox Karaoke V2 — fast & clean Lead Vocals, Harmonies/Adlibs, Instrumental",
        "model_filename": "chain:mel_band_roformer_inst_gabox_fv7.ckpt|mel_band_roformer_karaoke_gabox_v2.ckpt",
        "stems": ["Lead Vocals", "Harmonies", "Instrumental"],
        "badge": "FV7 + GABOX V2",
    },
    {
        "id": "vocal_fv7_harmo_aufr33",
        "name": "Fv7 + Harmonies / Adlibs — Aufr33 ViperX",
        "short_tag": "Fv7+Aufr33",
        "category": "vocal_harmo",
        "description": "2-stage pipeline: Gabox Fv7 -> Aufr33/ViperX Karaoke (SDR 10.20) — rock-solid lead vocal isolation",
        "model_filename": "chain:mel_band_roformer_inst_gabox_fv7.ckpt|mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt",
        "stems": ["Lead Vocals", "Harmonies", "Instrumental"],
        "badge": "SDR 10.20",
    },
    {
        "id": "vocal_karaoke_gabox_solo",
        "name": "Lead / Harmonies Only — Gabox Karaoke V2",
        "short_tag": "Karaoke GaboxV2",
        "category": "vocal_harmo",
        "description": "Single-pass Karaoke V2 — ideal for splitting an already-isolated Vocals/Acapella track into Lead + Harmonies/Adlibs",
        "model_filename": "karaoke:mel_band_roformer_karaoke_gabox_v2.ckpt",
        "stems": ["Lead Vocals", "Harmonies"],
        "badge": "ACAPELLA ONLY",
    },
    {
        "id": "vocal_mel_gabox_flowers_v10",
        "name": "Vocal / Inst — Mel-RoFormer Gabox Flowers v10",
        "short_tag": "Gabox Flowers v10",
        "category": "vocal_inst",
        "description": "UVR Online premium default — high fullness instrumental without vocal crossbleed",
        "model_filename": "mel_band_roformer_inst_gabox_flowers_v10.ckpt",
        "stems": ["Vocals", "Instrumental"],
        "badge": "UVR ONLINE PRO",
    },
    {
        "id": "vocal_bs_roformer",
        "name": "Vocal / Inst — BS-RoFormer (Best)",
        "short_tag": "BS-RoFormer",
        "category": "vocal_inst",
        "description": "BS-RoFormer ViperX (SDR 12.97) — Gold-standard vocal & instrumental isolation",
        "model_filename": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "stems": ["Vocals", "Instrumental"],
        "badge": "SOTA #1",
    },
    {
        "id": "vocal_ensemble_max",
        "name": "Vocal / Inst — Ensemble Max Quality",
        "short_tag": "Ensemble Max",
        "category": "vocal_inst",
        "description": "BS-RoFormer 1297 + Revive v3e (avg_wave) — Cleanest bleed control + fullest vocal tone",
        "model_filename": "ensemble:model_bs_roformer_ep_317_sdr_12.9755.ckpt+bs_roformer_vocals_revive_v3e_unwa.ckpt",
        "stems": ["Vocals", "Instrumental"],
        "badge": "ENSEMBLE MAX",
    },
    {
        "id": "vocal_bs_revive_v3e",
        "name": "Vocal / Inst — BS-RoFormer Revive v3e",
        "short_tag": "Revive v3e",
        "category": "vocal_inst",
        "description": "Unwa Revive v3e — Natural vocal fullness & airy top-end with clean instrumental",
        "model_filename": "bs_roformer_vocals_revive_v3e_unwa.ckpt",
        "stems": ["Vocals", "Instrumental"],
        "badge": "NATURAL",
    },
    {
        "id": "vocal_mel_bleedless",
        "name": "Vocal / Inst — Mel-Band Bleedless",
        "short_tag": "Bleedless",
        "category": "vocal_inst",
        "description": "Mel-Band RoFormer Kim FT2 Bleedless — Minimal instrumental bleed in acapellas",
        "model_filename": "mel_band_roformer_kim_ft2_bleedless_unwa.ckpt",
        "stems": ["Vocals", "Instrumental"],
        "badge": "BLEEDLESS",
    },
    {
        "id": "vocal_fast_onnx",
        "name": "Vocal / Inst — Fast ONNX (Kim Vocal 2)",
        "short_tag": "Kim Vocal 2",
        "category": "vocal_inst",
        "description": "66 MB MDX-Net ONNX — Fits in X3D 3D V-Cache, 5-8x faster on AMD/Intel/Weak GPU/CPU",
        "model_filename": "Kim_Vocal_2.onnx",
        "stems": ["Vocals", "Instrumental"],
        "badge": "FAST · ANY PC",
    },
    {
        "id": "stems_6_bs_roformer_sw",
        "name": "6 Stems — BS-RoFormer SW (Best)",
        "short_tag": "BS-RoFormer SW",
        "category": "stems",
        "description": "Vocals, Bass, Drums, Guitar, Piano, Other — Highest clarity 6-stem separation",
        "model_filename": "BS-Roformer-SW.ckpt",
        "stems": ["Vocals", "Bass", "Drums", "Guitar", "Piano", "Other"],
        "badge": "6 STEMS BEST",
    },
    {
        "id": "stems_4_htdemucs_ft",
        "name": "4 Stems — HTDemucs Fine-Tuned (HQ)",
        "short_tag": "HTDemucs FT",
        "category": "stems",
        "description": "Vocals, Drums, Bass, Other — High-accuracy 4-bag Meta Hybrid Transformer Demucs v4",
        "model_filename": "htdemucs_ft.yaml",
        "stems": ["Vocals", "Drums", "Bass", "Other"],
        "badge": "4 STEMS HQ",
    },
    {
        "id": "stems_4_htdemucs_fast",
        "name": "4 Stems — HTDemucs Fast",
        "short_tag": "HTDemucs Fast",
        "category": "stems",
        "description": "Vocals, Drums, Bass, Other — 4x faster single-model Demucs for weak GPUs & laptops",
        "model_filename": "htdemucs.yaml",
        "stems": ["Vocals", "Drums", "Bass", "Other"],
        "badge": "4X FAST",
    },
    {
        "id": "stems_6_htdemucs",
        "name": "6 Stems — HTDemucs 6s (Fast)",
        "short_tag": "HTDemucs 6s",
        "category": "stems",
        "description": "Vocals, Drums, Bass, Guitar, Piano, Other — Fast 6-stem option",
        "model_filename": "htdemucs_6s.yaml",
        "stems": ["Vocals", "Drums", "Bass", "Guitar", "Piano", "Other"],
        "badge": "6 STEMS FAST",
    },
]


class ProgressLogHandler(logging.Handler):
    """Captures audio-separator / tqdm log messages and translates them into UI progress events."""

    def __init__(self, req_id: int) -> None:
        super().__init__()
        self.req_id = req_id
        self.last_emit = 0.0

    def emit(self, record: logging.LogRecord) -> None:
        msg = self.format(record)
        now = time.monotonic()
        lower = msg.lower()

        stage = "separating"
        percent: float | None = None

        if "downloading" in lower or "download" in lower:
            stage = "downloading"
        elif "loading model" in lower or "load_model" in lower:
            stage = "loading"
            percent = 18.0
        elif "saving" in lower or "writing" in lower:
            stage = "saving"
            percent = 92.0
        elif "separation complete" in lower:
            stage = "done"
            percent = 100.0

        m = re.search(r"(\d{1,3}(?:\.\d+)?)%", msg)
        if m:
            val = float(m.group(1))
            if 0.0 <= val <= 100.0:
                percent = val

        # Throttle noisy messages
        if percent is None and (now - self.last_emit) < 0.25:
            return
        self.last_emit = now
        if percent is not None and stage != "downloading":
            percent = _scale_progress(percent)

        emit(
            {
                "type": "progress",
                "id": self.req_id,
                "stage": stage,
                "percent": percent,
                "message": msg.strip()[:220],
            }
        )


def _is_fp16_unsafe_gpu(gpu_name: str) -> bool:
    """GTX 16xx (TU116/TU117, sm_75 without Tensor Cores) frequently produces NaN in FP16."""
    lower = gpu_name.lower()
    return any(tok in lower for tok in ("gtx 16", "1650", "1660"))


def cuda_precision(model_names: list[str], gpu_name: str = "") -> str:
    if SAFE_GPU or _is_fp16_unsafe_gpu(gpu_name):
        return "fp32"
    return "native_fp16" if all("roformer" in m.lower() for m in model_names) else "autocast"


class SeparationEngine:
    def __init__(self) -> None:
        self.models_dir = Path(__file__).resolve().parent.parent / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.separator = None
        self.loaded_model: str | list[str] | None = None
        self.loaded_format: str | None = None
        self.loaded_output_dir: str | None = None
        self.loaded_precision_mode: str | None = None
        self.loaded_device_mode: str | None = None
        self._gpu_tuned = False

    def _resolve_device(self, device_mode: str | None) -> tuple[str, str, str]:
        """
        Map user-requested device_mode ('auto' | 'cuda' | 'mps' | 'directml' | 'hybrid' | 'cpu')
        against actual hardware. Returns (resolved_mode, torch_backend, human_label).
        """
        hw_backend, _, _ = self._detect_hardware()
        req = (device_mode or "auto").strip().lower()

        if req == "cpu":
            return "cpu", "cpu", "CPU"
        if req == "mps":
            if hw_backend == "mps":
                return "mps", "mps", "Apple MPS"
            return "cpu", "cpu", "CPU"
        if req == "directml":
            if hw_backend == "directml":
                return "directml", "directml", "DirectML GPU"
            return "cpu", "cpu", "CPU"
        if req == "cuda":
            if hw_backend == "cuda":
                return "cuda", "cuda", "CUDA"
            if hw_backend == "mps":
                return "mps", "mps", "Apple MPS"
            if hw_backend == "directml":
                return "directml", "directml", "DirectML GPU"
            return "cpu", "cpu", "CPU"
        if req in ("hybrid", "cpu_gpu", "gpu"):
            if hw_backend == "cuda":
                return "hybrid", "cuda", "CPU + GPU"
            if hw_backend == "mps":
                return "mps", "mps", "Apple MPS"
            if hw_backend == "directml":
                return "directml", "directml", "DirectML GPU"
            return "cpu", "cpu", "CPU"

        # auto
        if hw_backend == "cuda":
            return "cuda", "cuda", "CUDA"
        if hw_backend == "mps":
            return "mps", "mps", "Apple MPS"
        if hw_backend == "directml":
            return "directml", "directml", "DirectML GPU"
        return "cpu", "cpu", "CPU"

    @staticmethod
    def _apply_device_override(sep: Any, torch_backend: str, resolved_mode: str) -> None:
        """Apply explicit CPU / CUDA / MPS / Hybrid (CPU+GPU) execution settings on an audio-separator instance."""
        import torch

        if torch_backend == "cpu":
            sep.torch_device = torch.device("cpu")
            sep.onnx_execution_provider = ["CPUExecutionProvider"]
            sep.use_autocast = False
            sep.use_native_fp16 = False
        elif torch_backend == "mps":
            sep.torch_device = torch.device("mps")
            providers = list(getattr(sep, "onnx_execution_provider", []) or [])
            if "CoreMLExecutionProvider" in providers:
                sep.onnx_execution_provider = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
            else:
                sep.onnx_execution_provider = ["CPUExecutionProvider"]
            sep.use_autocast = False
            sep.use_native_fp16 = False
        elif torch_backend == "directml":
            sep.use_autocast = False
            sep.use_native_fp16 = False
        elif torch_backend == "cuda":
            sep.torch_device = torch.device("cuda")
            providers = list(getattr(sep, "onnx_execution_provider", []) or [])
            if resolved_mode == "hybrid":
                # Hybrid: GPU runs primary inference while CPU EP stands ready as cooperative fallback
                sep.onnx_execution_provider = (
                    ["CUDAExecutionProvider", "CPUExecutionProvider"]
                    if "CUDAExecutionProvider" in providers
                    else ["CPUExecutionProvider"]
                )
            elif "CUDAExecutionProvider" in providers:
                sep.onnx_execution_provider = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    def _detect_hardware(self) -> tuple[str, str, int]:
        """Detect best available backend: ('cuda' | 'mps' | 'directml' | 'cpu', display_name, vram_mb)."""
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = int(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024))
            return "cuda", name, vram

        # Apple Silicon Metal Performance Shaders (MPS)
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            chip_name = "Apple Silicon GPU (MPS)"
            try:
                import subprocess

                out = subprocess.check_output(
                    ["sysctl", "-n", "machdep.cpu.brand_string"],
                    stderr=subprocess.DEVNULL,
                    text=True,
                ).strip()
                if out:
                    chip_name = f"{out} (MPS)"
            except Exception:
                pass
            return "mps", chip_name, 0

        # DirectML (DirectX 12 GPU: AMD Radeon, Intel Arc / Iris Xe, older NVIDIA GTX 10xx)
        try:
            import torch_directml  # type: ignore

            if torch_directml.is_available():
                dml_name = torch_directml.device_name(0) if hasattr(torch_directml, "device_name") else "DirectX 12 GPU"
                return "directml", dml_name, 0
        except Exception:
            pass

        logical = os.cpu_count() or 4
        phys = max(2, logical // 2)
        return "cpu", f"CPU ({phys}P/{logical}T)", 0

    def _tune_gpu_runtime(self) -> None:
        if self._gpu_tuned:
            return
        import torch

        # Optimal CPU threading for Ryzen X3D / modern multi-core CPUs:
        # Use physical core count for intra-op math so 66MB ONNX weights stay hot in L3 3D V-Cache without SMT thrashing.
        logical = os.cpu_count() or 4
        phys = max(2, logical // 2)
        os.environ.setdefault("OMP_NUM_THREADS", str(phys))
        os.environ.setdefault("MKL_NUM_THREADS", str(phys))
        try:
            torch.set_num_threads(phys)
        except Exception:
            pass

        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            sys.stderr.write(
                f"[worker] {torch.cuda.get_device_name(0)} sm_{major}{minor}, torch {torch.__version__}, "
                f"cuDNN {torch.backends.cudnn.version()}, safe_gpu={SAFE_GPU}\n"
            )
            if SAFE_GPU:
                torch.backends.cudnn.benchmark = False
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            else:
                # Zero-loss Tensor Core TF32 acceleration for Ampere/Ada/Blackwell (sm_80+)
                if major >= 8:
                    torch.backends.cuda.matmul.allow_tf32 = True
                    torch.backends.cudnn.allow_tf32 = True
                    torch.set_float32_matmul_precision("high")
                # Forced cuDNN autotune / cuDNN attention are the riskiest native paths on
                # Blackwell (RTX 50, sm_100/sm_120), so keep PyTorch's own defaults there.
                if major < 10:
                    torch.backends.cudnn.benchmark = True
                    if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
                        torch.backends.cuda.enable_cudnn_sdp(True)
        self._gpu_tuned = True

    def get_info(self) -> dict[str, Any]:
        self._tune_gpu_runtime()
        import torch

        try:
            as_version = importlib.metadata.version("audio-separator")
        except Exception:
            as_version = "unknown"

        backend, gpu_name, vram_mb = self._detect_hardware()
        cuda_ok = backend == "cuda"
        logical = os.cpu_count() or 4
        phys = max(2, logical // 2)
        cpu_name = f"CPU ({phys}P/{logical}T)"
        platform_name = "macos" if sys.platform == "darwin" else "windows" if sys.platform == "win32" else "linux"
        if cuda_ok:
            available_devices = ["auto", "cuda", "hybrid", "cpu"]
        elif backend == "mps":
            available_devices = ["auto", "mps", "cpu"]
        elif backend == "directml":
            available_devices = ["auto", "directml", "cpu"]
        else:
            available_devices = ["auto", "cpu"]
        default_device = "auto"

        presets = []
        for p in CURATED_PRESETS:
            mf = p["model_filename"]
            if mf.startswith("ensemble:"):
                parts = mf[len("ensemble:"):].split("+")
            elif mf.startswith("chain:"):
                parts = mf[len("chain:"):].split("|")
            elif mf.startswith("karaoke:"):
                parts = [mf[len("karaoke:"):]]
            else:
                parts = [mf]
            paths = [self.models_dir / name for name in parts]
            custom_cfgs = [
                self.models_dir / CUSTOM_MODELS[name]["config"]
                for name in parts
                if name in CUSTOM_MODELS
            ]
            all_exist = all(mp.exists() for mp in paths) and all(cp.exists() for cp in custom_cfgs)
            total_mb = round(sum(mp.stat().st_size for mp in paths) / (1024 * 1024), 1) if all_exist else None
            presets.append(
                {
                    **p,
                    "downloaded": all_exist,
                    "size_mb": total_mb,
                }
            )

        return {
            "platform": platform_name,
            "backend": backend,
            "auto_resolved_device": backend,
            "cuda_available": cuda_ok,
            "directml_available": backend == "directml",
            "mps_available": backend == "mps",
            "gpu_name": gpu_name,
            "cpu_name": cpu_name,
            "vram_mb": vram_mb,
            "cpu_threads": logical,
            "available_devices": available_devices,
            "default_device": default_device,
            "loaded_device_mode": self.loaded_device_mode,
            "torch_version": torch.__version__,
            "audio_separator_version": as_version,
            "ffmpeg_path": FFMPEG_PATH,
            "models_dir": str(self.models_dir),
            "loaded_model": (
                " + ".join(self.loaded_model)
                if isinstance(self.loaded_model, list)
                else self.loaded_model
            ),
            "presets": presets,
        }

    def warmup(self, model_filename: str, output_dir: str, device_mode: str | None = None) -> dict[str, Any]:
        """Silently pre-loads an already-cached model into GPU VRAM for 0.0s first-click latency."""
        self._tune_gpu_runtime()
        resolved_mode, torch_backend, _ = self._resolve_device(device_mode)
        _, gpu_name, _ = self._detect_hardware()
        if torch_backend != "cuda":
            return {"warmed": False, "reason": f"device-{resolved_mode}"}
        if model_filename.startswith("ensemble:"):
            return {"warmed": False, "reason": "ensemble-skip"}
        if model_filename.startswith("chain:"):
            model_filename = model_filename[len("chain:"):].split("|", 1)[0]
        elif model_filename.startswith("karaoke:"):
            model_filename = model_filename[len("karaoke:"):]
        if not (self.models_dir / model_filename).exists():
            return {"warmed": False, "reason": "not-cached"}
        if (
            self.loaded_model == model_filename
            and self.loaded_device_mode == resolved_mode
            and self.separator is not None
        ):
            return {"warmed": True, "already_loaded": True}

        precision_mode = cuda_precision([model_filename], gpu_name)
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.separator = _build_separator(
            log_level=logging.WARNING,
            model_file_dir=str(self.models_dir),
            output_dir=output_dir,
            output_format="WAV",
            normalization_threshold=0.99,
            sample_rate=44100,
            use_autocast=(precision_mode == "autocast"),
            use_native_fp16=(precision_mode == "native_fp16"),
            use_soundfile=True,
        )
        self._apply_device_override(self.separator, torch_backend, resolved_mode)
        _register_custom_models()
        ensure_custom_model_files(self.models_dir, [model_filename])
        self.separator.load_model(model_filename=model_filename)
        self.loaded_format = "WAV"
        self.loaded_output_dir = output_dir
        self.loaded_precision_mode = precision_mode
        self.loaded_device_mode = resolved_mode
        self.loaded_model = model_filename
        return {"warmed": True, "model": model_filename, "device_mode": resolved_mode}

    def unload(self) -> None:
        import torch

        self.separator = None
        self.loaded_model = None
        self.loaded_device_mode = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif hasattr(torch, "mps") and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            try:
                torch.mps.empty_cache()
            except Exception:
                pass

    def separate(
        self,
        req_id: int,
        input_path: str,
        output_dir: str,
        model_filename: str,
        output_format: str = "WAV",
        single_stem: str | None = None,
        sample_rate: int = 44100,
        device_mode: str = "auto",
    ) -> dict[str, Any]:
        from audio_separator.separator import Separator

        src = Path(input_path)
        if not src.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        self._tune_gpu_runtime()
        resolved_mode, torch_backend, device_label = self._resolve_device(device_mode)
        _, gpu_name, _ = self._detect_hardware()

        t0 = time.perf_counter()
        emit(
            {
                "type": "progress",
                "id": req_id,
                "stage": "loading",
                "percent": 5.0,
                "message": f"Preparing {model_filename} on {device_label}...",
            }
        )

        # Attach progress log handler + active tqdm tracker
        global _ACTIVE_REQ_ID, _ACTIVE_STAGE, _ACTIVE_DEVICE_LABEL, _PROGRESS_RANGE
        _ACTIVE_REQ_ID = req_id
        _ACTIVE_STAGE = "loading"
        _ACTIVE_DEVICE_LABEL = device_label
        _PROGRESS_RANGE = (0.0, 100.0)
        sep_logger = logging.getLogger("audio_separator")
        handler = ProgressLogHandler(req_id)
        handler.setFormatter(logging.Formatter("%(message)s"))
        sep_logger.addHandler(handler)

        try:
            is_chain = model_filename.startswith("chain:")
            is_karaoke_solo = model_filename.startswith("karaoke:")

            def _run_single_stage(
                stage_model: str,
                stage_input: Path,
                stage_out_dir: Path,
                stage_format: str,
                stage_single_stem: str | None,
                pct_range: tuple[float, float],
                stage_label_prefix: str = "",
            ) -> list[Path]:
                global _ACTIVE_STAGE, _PROGRESS_RANGE
                _PROGRESS_RANGE = pct_range
                is_ensemble = stage_model.startswith("ensemble:")
                model_spec: str | list[str] = (
                    stage_model[len("ensemble:"):].split("+")
                    if is_ensemble
                    else stage_model
                )
                model_names = model_spec if isinstance(model_spec, list) else [model_spec]
                if torch_backend == "cuda":
                    precision_mode = cuda_precision(model_names, gpu_name)
                else:
                    precision_mode = "fp32"
                use_sf = stage_format.upper() in ("WAV", "FLAC")
                use_dml = torch_backend == "directml"

                def _exec(mode: str, force_cpu: bool = False) -> list[str]:
                    global _ACTIVE_STAGE
                    eff_backend = "cpu" if force_cpu else torch_backend
                    eff_mode = "cpu" if force_cpu else resolved_mode
                    eff_label = "CPU" if force_cpu else device_label
                    eff_dml = False if force_cpu else use_dml
                    need_reinit = (
                        self.separator is None
                        or self.loaded_format != stage_format
                        or self.loaded_precision_mode != mode
                        or self.loaded_device_mode != eff_mode
                        or (is_ensemble != (isinstance(self.loaded_model, list)))
                    )
                    need_reload_model = need_reinit or (self.loaded_model != model_spec)

                    if need_reinit:
                        if self.separator is not None:
                            self.unload()
                        extra_kwargs: dict[str, Any] = {}
                        if eff_mode in ("hybrid", "mps", "directml"):
                            extra_kwargs["mdxc_params"] = {
                                "segment_size": 256,
                                "override_model_segment_size": False,
                                "batch_size": 1,
                                "overlap": None,
                                "pitch_shift": 0,
                            }
                        self.separator = _build_separator(
                            log_level=logging.INFO,
                            model_file_dir=str(self.models_dir),
                            output_dir=str(stage_out_dir),
                            output_format=stage_format,
                            output_single_stem=stage_single_stem,
                            normalization_threshold=0.99,
                            sample_rate=sample_rate,
                            use_autocast=(mode == "autocast"),
                            use_native_fp16=(mode == "native_fp16"),
                            use_directml=eff_dml,
                            use_soundfile=use_sf,
                            ensemble_algorithm="avg_wave" if is_ensemble else None,
                            **extra_kwargs,
                        )
                        self._apply_device_override(self.separator, eff_backend, eff_mode)
                        self.loaded_format = stage_format
                        self.loaded_output_dir = str(stage_out_dir)
                        self.loaded_precision_mode = mode
                        self.loaded_device_mode = eff_mode
                        self.loaded_model = None
                    else:
                        self.separator.logger.setLevel(logging.INFO)
                        self.separator.output_dir = str(stage_out_dir)
                        self.separator.output_single_stem = stage_single_stem
                        if getattr(self.separator, "model_instance", None) is not None:
                            self.separator.model_instance.output_dir = str(stage_out_dir)
                            self.separator.model_instance.output_single_stem = stage_single_stem
                        self.loaded_output_dir = str(stage_out_dir)

                    if need_reload_model:
                        all_cached = all((self.models_dir / m).exists() for m in model_names)
                        label = " + ".join(model_names) if is_ensemble else stage_model
                        emit(
                            {
                                "type": "progress",
                                "id": req_id,
                                "stage": "loading" if all_cached else "downloading",
                                "percent": _scale_progress(12.0 if all_cached else 5.0),
                                "message": (
                                    f"{stage_label_prefix}Loading {label} on {eff_label}..."
                                    if all_cached
                                    else f"{stage_label_prefix}Downloading model(s) {label} (first time only)..."
                                ),
                            }
                        )
                        _register_custom_models()
                        ensure_custom_model_files(self.models_dir, model_names)
                        self.separator.load_model(model_filename=model_spec)
                        self.loaded_model = model_spec

                    _ACTIVE_STAGE = "separating"
                    emit(
                        {
                            "type": "progress",
                            "id": req_id,
                            "stage": "separating",
                            "percent": _scale_progress(25.0),
                            "message": (
                                f"{stage_label_prefix}Running 2-model Ensemble on {stage_input.name} ({eff_label})..."
                                if is_ensemble
                                else f"{stage_label_prefix}Separating {stage_input.name} on {eff_label}..."
                            ),
                        }
                    )
                    return self.separator.separate(str(stage_input))

                try:
                    raw_files = _exec(precision_mode)
                except (Exception, SystemExit) as exc:
                    err_lower = str(exc).lower()
                    fp16_or_cuda = (
                        isinstance(exc, SystemExit)
                        or "non-finite" in err_lower
                        or "nan" in err_lower
                        or "cuda" in err_lower
                        or "cudnn" in err_lower
                        or "half" in err_lower
                    )
                    if torch_backend == "cuda" and precision_mode != "fp32" and fp16_or_cuda:
                        sys.stderr.write(
                            f"[worker] {precision_mode} failed ({exc}); retrying in FP32\n"
                        )
                        self.unload()
                        raw_files = _exec("fp32")
                    elif torch_backend in ("mps", "directml") and not isinstance(exc, FileNotFoundError):
                        sys.stderr.write(
                            f"[worker] {torch_backend} failed ({exc}); retrying on CPU\n"
                        )
                        self.unload()
                        raw_files = _exec("fp32", force_cpu=True)
                    else:
                        raise

                resolved_paths: list[Path] = []
                for f in raw_files:
                    fp = Path(f)
                    if not fp.is_absolute():
                        fp = stage_out_dir / fp
                    resolved_paths.append(fp)
                return resolved_paths

            def _safe_target_path(base_stem: str, tag: str, model_tag: str, ext: str) -> Path:
                clean_base = re.sub(r'[<>:"/\\|?*]', "_", base_stem).strip(". ") or "track"
                suffix = f"_({tag})_{model_tag}{ext}"
                budget = max(12, 232 - len(str(out_dir)) - len(suffix))
                if len(clean_base) > budget:
                    clean_base = clean_base[:budget].rstrip("_. ") or "track"
                return out_dir / f"{clean_base}{suffix}"

            def _transcode_mp3(src_wav: Path, dst_mp3: Path) -> None:
                import subprocess
                ffmpeg_bin = os.environ.get("FFMPEG_BINARY") or "ffmpeg"
                subprocess.run(
                    [ffmpeg_bin, "-y", "-v", "error", "-i", str(src_wav), "-b:a", "320k", str(dst_mp3)],
                    check=True,
                )

            stems: list[dict[str, Any]] = []

            if is_chain:
                stage1_model, stage2_model = model_filename[len("chain:"):].split("|", 1)
                tmp_dir = Path(tempfile.mkdtemp(prefix=".utwo_chain_", dir=str(out_dir)))
                try:
                    # Pass 1: Vocal / Instrumental separation (lossless WAV if final format is MP3 so Pass 2 gets full quality)
                    s1_fmt = "WAV" if output_format.upper() == "MP3" else output_format
                    s1_files = _run_single_stage(
                        stage_model=stage1_model,
                        stage_input=src,
                        stage_out_dir=tmp_dir,
                        stage_format=s1_fmt,
                        stage_single_stem=None,
                        pct_range=(6.0, 50.0),
                        stage_label_prefix="[1/2] ",
                    )
                    s1_vocals: Path | None = None
                    s1_inst: Path | None = None
                    for fp in s1_files:
                        sn = infer_stem_name(fp.name)
                        if sn == "Vocals":
                            s1_vocals = fp
                        elif sn == "Instrumental":
                            s1_inst = fp
                    if s1_vocals is None or not s1_vocals.exists():
                        raise RuntimeError("Stage 1 did not produce a Vocals stem for harmony separation.")

                    # Move/encode Stage 1 Instrumental to final output directory
                    final_ext = f".{output_format.lower()}"
                    s1_tag = Path(stage1_model).stem[:28]
                    s2_tag = Path(stage2_model).stem[:28]
                    if s1_inst is not None and s1_inst.exists():
                        dst_inst = _safe_target_path(src.stem, "Instrumental", s1_tag, final_ext)
                        if output_format.upper() == "MP3" and s1_inst.suffix.lower() != ".mp3":
                            _transcode_mp3(s1_inst, dst_inst)
                        else:
                            shutil.move(str(s1_inst), str(dst_inst))
                        stems.append(
                            {
                                "name": "Instrumental",
                                "filename": dst_inst.name,
                                "path": str(dst_inst.resolve()),
                                "size_bytes": dst_inst.stat().st_size if dst_inst.exists() else 0,
                            }
                        )

                    # Free Stage 1 model before loading Stage 2 Karaoke RoFormer (prevents VRAM OOM on 8-12GB GPUs)
                    self.unload()

                    # Pass 2: Split Stage 1 Vocals -> Lead Vocals + Harmonies / Adlibs
                    s2_tmp = tmp_dir / "s2"
                    s2_tmp.mkdir(parents=True, exist_ok=True)
                    s2_files = _run_single_stage(
                        stage_model=stage2_model,
                        stage_input=s1_vocals,
                        stage_out_dir=s2_tmp,
                        stage_format=output_format,
                        stage_single_stem=None,
                        pct_range=(52.0, 96.0),
                        stage_label_prefix="[2/2] ",
                    )
                    for fp, mapped_name in _map_karaoke_stems(s2_files):
                        dst = _safe_target_path(src.stem, mapped_name, s2_tag, fp.suffix or final_ext)
                        shutil.move(str(fp), str(dst))
                        stems.append(
                            {
                                "name": mapped_name,
                                "filename": dst.name,
                                "path": str(dst.resolve()),
                                "size_bytes": dst.stat().st_size if dst.exists() else 0,
                            }
                        )
                finally:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
            elif is_karaoke_solo:
                actual_model = model_filename[len("karaoke:"):]
                tmp_dir = Path(tempfile.mkdtemp(prefix=".utwo_kara_", dir=str(out_dir)))
                try:
                    k_files = _run_single_stage(
                        stage_model=actual_model,
                        stage_input=src,
                        stage_out_dir=tmp_dir,
                        stage_format=output_format,
                        stage_single_stem=single_stem,
                        pct_range=(5.0, 96.0),
                    )
                    k_tag = Path(actual_model).stem[:28]
                    final_ext = f".{output_format.lower()}"
                    for fp, mapped_name in _map_karaoke_stems(k_files):
                        dst = _safe_target_path(src.stem, mapped_name, k_tag, fp.suffix or final_ext)
                        shutil.move(str(fp), str(dst))
                        stems.append(
                            {
                                "name": mapped_name,
                                "filename": dst.name,
                                "path": str(dst.resolve()),
                                "size_bytes": dst.stat().st_size if dst.exists() else 0,
                            }
                        )
                finally:
                    shutil.rmtree(tmp_dir, ignore_errors=True)
            else:
                output_paths = _run_single_stage(
                    stage_model=model_filename,
                    stage_input=src,
                    stage_out_dir=out_dir,
                    stage_format=output_format,
                    stage_single_stem=single_stem,
                    pct_range=(5.0, 96.0),
                )
                names = [infer_stem_name(fp.name) for fp in output_paths]
                # 2-stem vocal models (e.g. Revive v3e) call the music stem "other"
                if sorted(names) == ["Other", "Vocals"]:
                    names = ["Instrumental" if n == "Other" else n for n in names]
                for fpath, stem_name in zip(output_paths, names):
                    stems.append(
                        {
                            "name": stem_name,
                            "filename": fpath.name,
                            "path": str(fpath.resolve()),
                            "size_bytes": fpath.stat().st_size if fpath.exists() else 0,
                        }
                    )

            # In Hybrid (CPU + GPU) mode, keep GPU VRAM tidy after separation finishes
            if resolved_mode == "hybrid" and torch_backend == "cuda":
                import torch
                torch.cuda.empty_cache()

            elapsed = round(time.perf_counter() - t0, 2)

            # Sort stems nicely: Lead Vocals, Harmonies, Vocals, Instrumental, Drums, Bass, Guitar, Piano, Other
            order = {
                "Lead Vocals": 0,
                "Harmonies": 1,
                "Vocals": 2,
                "Instrumental": 3,
                "Drums": 4,
                "Bass": 5,
                "Guitar": 6,
                "Piano": 7,
                "Other": 8,
            }
            stems.sort(key=lambda s: (order.get(s["name"], 99), s["name"]))

            # Analyze Key, BPM & Time Signature from the separated stems so we can embed them
            # cleanly into the organized output filenames before handing stems back to the UI.
            analysis: dict[str, Any] | None = None
            try:
                _PROGRESS_RANGE = (0.0, 100.0)
                emit(
                    {
                        "type": "progress",
                        "id": req_id,
                        "stage": "analyzing",
                        "percent": 97.0,
                        "message": "Analyzing Key, BPM & Time Signature...",
                    }
                )
                worker_dir = str(Path(__file__).resolve().parent)
                if worker_dir not in sys.path:
                    sys.path.insert(0, worker_dir)
                import music_analysis

                analysis = music_analysis.analyze_stems(stems=stems, fallback_path=str(src))
            except Exception as exc:
                sys.stderr.write(f"[worker] music analysis warning: {exc}\n")

            # Rename separated stems into clean, DAW-ready filenames:
            #   <Song> [<BPM>BPM <Key> <TimeSig>] - <Stem> (<ModelTag>).<ext>
            stems = organize_stem_filenames(
                stems=stems,
                song_stem=src.stem,
                model_filename=model_filename,
                out_dir=out_dir,
                analysis=analysis,
            )

            missing = [s["name"] for s in stems if not Path(s["path"]).is_file()]
            if missing or not stems:
                raise RuntimeError(
                    f"Separation finished but stem file(s) are missing: {', '.join(missing) or 'all'}"
                )

            elapsed = round(time.perf_counter() - t0, 2)

            emit(
                {
                    "type": "progress",
                    "id": req_id,
                    "stage": "done",
                    "percent": 100.0,
                    "message": f"Completed in {elapsed}s ({len(stems)} stems)",
                }
            )

            return {
                "stems": stems,
                "analysis": analysis,
                "elapsed_sec": elapsed,
                "output_dir": str(out_dir.resolve()),
                "model_filename": model_filename,
                "device_mode": resolved_mode,
            }
        finally:
            _ACTIVE_REQ_ID = None
            _PROGRESS_RANGE = (0.0, 100.0)
            sep_logger.removeHandler(handler)


def short_model_tag(model_filename: str) -> str:
    """Return a clean, compact human-readable model tag for organized output filenames."""
    for p in CURATED_PRESETS:
        if p.get("model_filename") == model_filename and p.get("short_tag"):
            return str(p["short_tag"])
    raw = model_filename
    for prefix in ("chain:", "ensemble:", "karaoke:"):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
    parts = re.split(r"[|+]", raw)
    cleaned_parts = [re.sub(r"[_]+", " ", Path(pt).stem).strip() for pt in parts if pt.strip()]
    tag = "+".join(cleaned_parts) or "UVR"
    tag = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", tag).strip(". ")
    return tag[:26].strip() or "UVR"


def _sanitize_filename_piece(text: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned


def _format_music_meta_tag(analysis: dict[str, Any] | None) -> str:
    """Format '[131BPM C#m 4-4]' (Windows-safe) from music_analysis output, or '' if unavailable."""
    if not analysis:
        return ""
    parts: list[str] = []
    bpm = analysis.get("bpm")
    if isinstance(bpm, (int, float)) and bpm > 0:
        bpm_str = str(int(round(bpm))) if abs(bpm - round(bpm)) < 0.05 else f"{bpm:.1f}"
        parts.append(f"{bpm_str}BPM")
    key_short = str(analysis.get("key_short") or "").strip()
    if key_short and key_short not in ("—", "-", "Unknown"):
        parts.append(_sanitize_filename_piece(key_short))
    ts = str(analysis.get("time_signature") or "").strip()
    if ts:
        # '/' is illegal in Windows filenames; use '-' (e.g., 4/4 -> 4-4, 6/8 -> 6-8)
        parts.append(_sanitize_filename_piece(ts.replace("/", "-")))
    return f"[{' '.join(parts)}]" if parts else ""


def organize_stem_filenames(
    stems: list[dict[str, Any]],
    song_stem: str,
    model_filename: str,
    out_dir: Path,
    analysis: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """
    Rename separated stem files into a neat, uniform studio convention:
      <Song> [<BPM>BPM <Key> <TimeSig>] - <Stem> (<ModelTag>).<ext>
    Respects Windows MAX_PATH (260 chars) and preserves Thai/Unicode characters.
    """
    model_tag = _sanitize_filename_piece(short_model_tag(model_filename)) or "UVR"
    meta_tag = _format_music_meta_tag(analysis)
    base_song = _sanitize_filename_piece(song_stem) or "track"
    used_targets: set[str] = set()
    updated: list[dict[str, Any]] = []

    for s in stems:
        src_path = Path(s["path"])
        if not src_path.exists():
            updated.append(s)
            continue

        ext = src_path.suffix or ".wav"
        stem_label = _sanitize_filename_piece(str(s.get("name") or "Stem")) or "Stem"
        suffix = (
            f" {meta_tag} - {stem_label} ({model_tag}){ext}"
            if meta_tag
            else f" - {stem_label} ({model_tag}){ext}"
        )

        # Keep full path comfortably below Windows MAX_PATH (260 chars)
        max_name = max(40, 240 - len(str(out_dir)) - 1)
        song_budget = max(8, max_name - len(suffix))
        trimmed_song = base_song[:song_budget].rstrip(" ._-") or "track"
        candidate_name = f"{trimmed_song}{suffix}"

        # Deduplicate if two stems ever share the same label
        if candidate_name.lower() in used_targets:
            idx = 2
            while True:
                alt = f"{trimmed_song} {meta_tag} - {stem_label} {idx} ({model_tag}){ext}" if meta_tag else f"{trimmed_song} - {stem_label} {idx} ({model_tag}){ext}"
                if alt.lower() not in used_targets:
                    candidate_name = alt
                    break
                idx += 1
        used_targets.add(candidate_name.lower())

        dst_path = out_dir / candidate_name
        try:
            if src_path.resolve() != dst_path.resolve():
                os.replace(str(src_path), str(dst_path))
            final_path = dst_path
        except OSError as exc:
            sys.stderr.write(f"[worker] stem rename warning ({src_path.name} -> {dst_path.name}): {exc}\n")
            final_path = src_path

        updated.append(
            {
                **s,
                "filename": final_path.name,
                "path": str(final_path.resolve()),
                "size_bytes": final_path.stat().st_size if final_path.exists() else s.get("size_bytes", 0),
            }
        )

    return updated


def _map_karaoke_stems(files: list[Path]) -> list[tuple[Path, str]]:
    """
    Label a Karaoke model's two outputs as Lead Vocals / Harmonies. Karaoke RoFormers name their
    lead stem "Vocals" (or "Lead Vocals") and everything else (backing vocals, choir, adlibs)
    "Instrumental"/"Other"/"Karaoke". Each label is used once, so two outputs can never be
    moved onto the same file and silently overwrite each other.
    """
    lead_like = {"Vocals", "Lead Vocals"}
    leads = [fp for fp in files if infer_stem_name(fp.name) in lead_like]
    lead = leads[0] if len(leads) == 1 else None
    mapped: list[tuple[Path, str]] = []
    used: set[str] = set()
    for fp in files:
        name = "Lead Vocals" if fp == lead else "Harmonies"
        if name in used:
            name = "Harmonies" if name == "Lead Vocals" else "Lead Vocals"
        if name in used:
            raise RuntimeError(f"Karaoke model produced unexpected stems: {[f.name for f in files]}")
        used.add(name)
        mapped.append((fp, name))
    return mapped


def infer_stem_name(filename: str) -> str:
    """Extract clean stem label from audio-separator output filename like 'song_(Vocals)_model.wav'."""
    matches = re.findall(r"\(([^()]+)\)", filename)
    known = {
        "lead vocals": "Lead Vocals",
        "lead_vocals": "Lead Vocals",
        "lead": "Lead Vocals",
        "harmonies": "Harmonies",
        "backing vocals": "Harmonies",
        "backing_vocals": "Harmonies",
        "backing": "Harmonies",
        "adlibs": "Harmonies",
        "vocals": "Vocals",
        "vocal": "Vocals",
        "instrumental": "Instrumental",
        "inst": "Instrumental",
        "no_vocals": "Instrumental",
        "no vocals": "Instrumental",
        "music": "Instrumental",
        "accompaniment": "Instrumental",
        "backing track": "Instrumental",
        "backing_track": "Instrumental",
        "drums": "Drums",
        "bass": "Bass",
        "guitar": "Guitar",
        "piano": "Piano",
        "other": "Other",
    }
    # audio-separator appends "_(<Stem>)_<model>" AFTER the input name, so the stem tag is the
    # LAST parenthesised group. Scanning from the end matters when the input name already holds
    # brackets: a song titled "Song (Vocals Mix)", or the 2nd pass of a chain whose input is
    # "<song>_(Vocals)_<model1>" and whose outputs read "<song>_(Vocals)_<model1>_(Instrumental)_<model2>".
    for m in reversed(matches):
        key = m.strip().lower()
        if key in known:
            return known[key]
    if matches:
        return matches[-1].strip().title()
    return Path(filename).stem


def main() -> None:
    engine = SeparationEngine()
    emit({"type": "ready", "pid": os.getpid()})

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = 0
        try:
            req = json.loads(line)
            req_id = int(req.get("id", 0))
            cmd = req.get("cmd", "")

            if cmd == "ping":
                emit({"type": "result", "id": req_id, "ok": True, "data": {"pong": True}})
            elif cmd == "info":
                emit({"type": "result", "id": req_id, "ok": True, "data": engine.get_info()})
            elif cmd == "warmup":
                res = engine.warmup(
                    model_filename=req.get("model_filename", "model_bs_roformer_ep_317_sdr_12.9755.ckpt"),
                    output_dir=req.get("output_dir", str(engine.models_dir.parent / "output")),
                    device_mode=req.get("device_mode"),
                )
                emit({"type": "result", "id": req_id, "ok": True, "data": res})
            elif cmd == "unload":
                engine.unload()
                emit({"type": "result", "id": req_id, "ok": True, "data": {"unloaded": True}})
            elif cmd == "separate":
                res = engine.separate(
                    req_id=req_id,
                    input_path=req["input_path"],
                    output_dir=req["output_dir"],
                    model_filename=req["model_filename"],
                    output_format=req.get("output_format", "WAV"),
                    single_stem=req.get("single_stem"),
                    sample_rate=int(req.get("sample_rate", 44100)),
                    device_mode=req.get("device_mode", "auto"),
                )
                emit({"type": "result", "id": req_id, "ok": True, "data": res})
            elif cmd == "analyze":
                worker_dir = str(Path(__file__).resolve().parent)
                if worker_dir not in sys.path:
                    sys.path.insert(0, worker_dir)
                import music_analysis

                res = music_analysis.analyze_stems(
                    stems=req.get("stems"),
                    fallback_path=req.get("fallback_path"),
                )
                emit({"type": "result", "id": req_id, "ok": True, "data": res})
            elif cmd == "shutdown":
                engine.unload()
                emit({"type": "result", "id": req_id, "ok": True, "data": {"bye": True}})
                break
            else:
                emit(
                    {
                        "type": "result",
                        "id": req_id,
                        "ok": False,
                        "error": f"Unknown command: {cmd}",
                    }
                )
        except SystemExit as exc:
            # Upstream audio-separator (e.g. mdxc_separator.load_model) calls sys.exit(1) on
            # RuntimeError (corrupt checkpoint, CUDA OOM, unsupported kernel). Keep worker alive.
            sys.stderr.write(traceback.format_exc() + "\n")
            engine.unload()
            emit(
                {
                    "type": "result",
                    "id": req_id,
                    "ok": False,
                    "error": f"Model load failed (code {exc.code}). If the model download was interrupted, delete it from the models folder and retry, or check GPU VRAM/driver.",
                }
            )
        except Exception as exc:
            sys.stderr.write(traceback.format_exc() + "\n")
            emit(
                {
                    "type": "result",
                    "id": req_id,
                    "ok": False,
                    "error": str(exc),
                }
            )


if __name__ == "__main__":
    main()
