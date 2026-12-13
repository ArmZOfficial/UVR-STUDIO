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
                    pct = float(m.group(1))
                    detail = m.group(2).strip()
                    stage = "downloading" if ("iB/s" in detail or "B/s" in detail) else _ACTIVE_STAGE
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

sys.stderr = _TqdmProgressStderr(_REAL_STDERR)
# Redirect default stdout to stderr so print() inside libraries never corrupts JSON IPC
sys.stdout = sys.stderr


def emit(payload: dict[str, Any]) -> None:
    line = json.dumps(payload, ensure_ascii=False)
    with _STDOUT_LOCK:
        _REAL_STDOUT.write(line + "\n")
        _REAL_STDOUT.flush()


def setup_portable_ffmpeg() -> str | None:
    """Expose imageio-ffmpeg's bundled binary as ffmpeg.exe in worker/bin."""
    try:
        import imageio_ffmpeg

        src = Path(imageio_ffmpeg.get_ffmpeg_exe())
        bin_dir = Path(__file__).resolve().parent / "bin"
        dst = bin_dir / "ffmpeg.exe"
        try:
            bin_dir.mkdir(parents=True, exist_ok=True)
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                # Copy atomically so concurrent startups or antivirus scans never leave a partial binary
                fd, tmp_name = tempfile.mkstemp(prefix=".ffmpeg.", suffix=".exe", dir=str(bin_dir))
                os.close(fd)
                tmp = Path(tmp_name)
                try:
                    shutil.copy2(src, tmp)
                    os.replace(tmp, dst)
                except Exception:
                    tmp.unlink(missing_ok=True)
                    raise
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
            os.environ["FFMPEG_BINARY"] = str(dst)
            return str(dst)
        except OSError:
            # Read-only install directory (e.g. Program Files): fall back to a writable temp dir
            fallback_dir = Path(tempfile.gettempdir()) / "utwo-uvr-bin"
            fallback_dir.mkdir(parents=True, exist_ok=True)
            fallback_dst = fallback_dir / "ffmpeg.exe"
            if not fallback_dst.exists() or fallback_dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, fallback_dst)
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


def _patch_audio_separator() -> None:
    """Runtime compatibility patches for upstream audio-separator edge cases on Windows."""
    import soundfile as sf
    from audio_separator.separator.common_separator import CommonSeparator

    if getattr(CommonSeparator, "_utwo_patched", False):
        return

    # 1. Upstream audio-separator 0.49.x copies sf.info(input).subtype (e.g. 'MPEG_LAYER_III'
    #    for MP3, 'VORBIS'/'OPUS' for OGG, 'FLOAT'/'PCM_32' for 32-bit WAV) straight into
    #    sf.write(..., subtype=output_subtype), crashing whenever saving WAV or FLAC from
    #    lossy or incompatible-bit-depth sources. Normalize to a valid subtype for the target.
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
        "category": "vocal_inst",
        "description": "Same default model as UVR Online (nextgen.uvronline.app) — full, clean instrumental",
        "model_filename": "mel_band_roformer_inst_gabox_fv7.ckpt",
        "stems": ["Vocals", "Instrumental"],
        "badge": "UVR ONLINE",
    },
    {
        "id": "vocal_mel_gabox_flowers_v10",
        "name": "Vocal / Inst — Mel-RoFormer Gabox Flowers v10",
        "category": "vocal_inst",
        "description": "UVR Online premium default — high fullness instrumental without vocal crossbleed",
        "model_filename": "mel_band_roformer_inst_gabox_flowers_v10.ckpt",
        "stems": ["Vocals", "Instrumental"],
        "badge": "UVR ONLINE PRO",
    },
    {
        "id": "vocal_bs_roformer",
        "name": "Vocal / Inst — BS-RoFormer (Best)",
        "category": "vocal_inst",
        "description": "BS-RoFormer ViperX (SDR 12.97) — Gold-standard vocal & instrumental isolation",
        "model_filename": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "stems": ["Vocals", "Instrumental"],
        "badge": "SOTA #1",
    },
    {
        "id": "vocal_ensemble_max",
        "name": "Vocal / Inst — Ensemble Max Quality",
        "category": "vocal_inst",
        "description": "BS-RoFormer 1297 + Revive v3e (avg_wave) — Cleanest bleed control + fullest vocal tone",
        "model_filename": "ensemble:model_bs_roformer_ep_317_sdr_12.9755.ckpt+bs_roformer_vocals_revive_v3e_unwa.ckpt",
        "stems": ["Vocals", "Instrumental"],
        "badge": "ENSEMBLE MAX",
    },
    {
        "id": "vocal_bs_revive_v3e",
        "name": "Vocal / Inst — BS-RoFormer Revive v3e",
        "category": "vocal_inst",
        "description": "Unwa Revive v3e — Natural vocal fullness & airy top-end with clean instrumental",
        "model_filename": "bs_roformer_vocals_revive_v3e_unwa.ckpt",
        "stems": ["Vocals", "Instrumental"],
        "badge": "NATURAL",
    },
    {
        "id": "vocal_mel_bleedless",
        "name": "Vocal / Inst — Mel-Band Bleedless",
        "category": "vocal_inst",
        "description": "Mel-Band RoFormer Kim FT2 Bleedless — Minimal instrumental bleed in acapellas",
        "model_filename": "mel_band_roformer_kim_ft2_bleedless_unwa.ckpt",
        "stems": ["Vocals", "Instrumental"],
        "badge": "BLEEDLESS",
    },
    {
        "id": "vocal_fast_onnx",
        "name": "Vocal / Inst — Fast ONNX (Kim Vocal 2)",
        "category": "vocal_inst",
        "description": "66 MB MDX-Net ONNX — Fits in X3D 3D V-Cache, 5-8x faster on AMD/Intel/Weak GPU/CPU",
        "model_filename": "Kim_Vocal_2.onnx",
        "stems": ["Vocals", "Instrumental"],
        "badge": "FAST · ANY PC",
    },
    {
        "id": "stems_6_bs_roformer_sw",
        "name": "6 Stems — BS-RoFormer SW (Best)",
        "category": "stems",
        "description": "Vocals, Bass, Drums, Guitar, Piano, Other — Highest clarity 6-stem separation",
        "model_filename": "BS-Roformer-SW.ckpt",
        "stems": ["Vocals", "Bass", "Drums", "Guitar", "Piano", "Other"],
        "badge": "6 STEMS BEST",
    },
    {
        "id": "stems_4_htdemucs_ft",
        "name": "4 Stems — HTDemucs Fine-Tuned (HQ)",
        "category": "stems",
        "description": "Vocals, Drums, Bass, Other — High-accuracy 4-bag Meta Hybrid Transformer Demucs v4",
        "model_filename": "htdemucs_ft.yaml",
        "stems": ["Vocals", "Drums", "Bass", "Other"],
        "badge": "4 STEMS HQ",
    },
    {
        "id": "stems_4_htdemucs_fast",
        "name": "4 Stems — HTDemucs Fast",
        "category": "stems",
        "description": "Vocals, Drums, Bass, Other — 4x faster single-model Demucs for weak GPUs & laptops",
        "model_filename": "htdemucs.yaml",
        "stems": ["Vocals", "Drums", "Bass", "Other"],
        "badge": "4X FAST",
    },
    {
        "id": "stems_6_htdemucs",
        "name": "6 Stems — HTDemucs 6s (Fast)",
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
        Map user-requested device_mode ('auto' | 'cuda' | 'hybrid' | 'cpu') against actual hardware.
        Returns (resolved_mode, torch_backend, human_label).
        """
        hw_backend, _, _ = self._detect_hardware()
        req = (device_mode or "auto").strip().lower()

        if req == "cpu":
            return "cpu", "cpu", "CPU"
        if req == "cuda":
            if hw_backend == "cuda":
                return "cuda", "cuda", "CUDA"
            if hw_backend == "directml":
                return "hybrid", "directml", "CPU + GPU"
            return "cpu", "cpu", "CPU"
        if req in ("hybrid", "cpu_gpu", "gpu"):
            if hw_backend == "cuda":
                return "hybrid", "cuda", "CPU + GPU"
            if hw_backend == "directml":
                return "hybrid", "directml", "CPU + GPU"
            return "cpu", "cpu", "CPU"

        # auto
        if hw_backend == "cuda":
            return "cuda", "cuda", "CUDA"
        if hw_backend == "directml":
            return "hybrid", "directml", "CPU + GPU"
        return "cpu", "cpu", "CPU"

    @staticmethod
    def _apply_device_override(sep: Any, torch_backend: str, resolved_mode: str) -> None:
        """Apply explicit CPU / CUDA / Hybrid (CPU+GPU) execution settings on an audio-separator instance."""
        import torch

        if torch_backend == "cpu":
            sep.torch_device = torch.device("cpu")
            sep.onnx_execution_provider = ["CPUExecutionProvider"]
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
        """Detect best available backend: ('cuda' | 'directml' | 'cpu', display_name, vram_mb)."""
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            vram = int(torch.cuda.get_device_properties(0).total_memory / (1024 * 1024))
            return "cuda", name, vram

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
        if cuda_ok:
            available_devices = ["cuda", "hybrid", "cpu"]
            default_device = "cuda"
        elif backend == "directml":
            available_devices = ["hybrid", "cpu"]
            default_device = "hybrid"
        else:
            available_devices = ["cpu"]
            default_device = "cpu"

        presets = []
        for p in CURATED_PRESETS:
            mf = p["model_filename"]
            parts = mf[len("ensemble:"):].split("+") if mf.startswith("ensemble:") else [mf]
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
            "backend": backend,
            "cuda_available": cuda_ok,
            "directml_available": backend == "directml",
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
        global _ACTIVE_REQ_ID, _ACTIVE_STAGE, _ACTIVE_DEVICE_LABEL
        _ACTIVE_REQ_ID = req_id
        _ACTIVE_STAGE = "loading"
        _ACTIVE_DEVICE_LABEL = device_label
        sep_logger = logging.getLogger("audio_separator")
        handler = ProgressLogHandler(req_id)
        handler.setFormatter(logging.Formatter("%(message)s"))
        sep_logger.addHandler(handler)

        try:
            is_ensemble = model_filename.startswith("ensemble:")
            model_spec: str | list[str] = (
                model_filename[len("ensemble:"):].split("+")
                if is_ensemble
                else model_filename
            )
            model_names = model_spec if isinstance(model_spec, list) else [model_spec]
            if torch_backend == "cuda":
                precision_mode = cuda_precision(model_names, gpu_name)
            else:
                # DirectML & CPU stay in safe FP32 to prevent NaN/driver issues
                precision_mode = "fp32"
            use_sf = output_format.upper() in ("WAV", "FLAC")
            use_dml = torch_backend == "directml"

            def _run_with_precision(mode: str) -> list[str]:
                global _ACTIVE_STAGE
                need_reinit = (
                    self.separator is None
                    or self.loaded_format != output_format
                    or self.loaded_precision_mode != mode
                    or self.loaded_device_mode != resolved_mode
                    or (is_ensemble != (isinstance(self.loaded_model, list)))
                )
                need_reload_model = need_reinit or (self.loaded_model != model_spec)

                if need_reinit:
                    if self.separator is not None:
                        self.unload()
                    extra_kwargs: dict[str, Any] = {}
                    if resolved_mode == "hybrid":
                        # Balanced VRAM footprint when running CPU + GPU cooperatively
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
                        output_dir=str(out_dir),
                        output_format=output_format,
                        output_single_stem=single_stem,
                        normalization_threshold=0.99,
                        sample_rate=sample_rate,
                        use_autocast=(mode == "autocast"),
                        use_native_fp16=(mode == "native_fp16"),
                        use_directml=use_dml,
                        use_soundfile=use_sf,
                        ensemble_algorithm="avg_wave" if is_ensemble else None,
                        **extra_kwargs,
                    )
                    self._apply_device_override(self.separator, torch_backend, resolved_mode)
                    self.loaded_format = output_format
                    self.loaded_output_dir = str(out_dir)
                    self.loaded_precision_mode = mode
                    self.loaded_device_mode = resolved_mode
                    self.loaded_model = None
                else:
                    # Keep model hot across different songs/folders, restore INFO logs
                    self.separator.logger.setLevel(logging.INFO)
                    self.separator.output_dir = str(out_dir)
                    self.separator.output_single_stem = single_stem
                    if getattr(self.separator, "model_instance", None) is not None:
                        self.separator.model_instance.output_dir = str(out_dir)
                        self.separator.model_instance.output_single_stem = single_stem
                    self.loaded_output_dir = str(out_dir)

                if need_reload_model:
                    all_cached = all((self.models_dir / m).exists() for m in model_names)
                    label = " + ".join(model_names) if is_ensemble else model_filename
                    emit(
                        {
                            "type": "progress",
                            "id": req_id,
                            "stage": "loading" if all_cached else "downloading",
                            "percent": 15.0 if all_cached else 8.0,
                            "message": (
                                f"Loading {label} on {device_label}..."
                                if all_cached
                                else f"Downloading model(s) {label} (first time only)..."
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
                        "percent": 30.0,
                        "message": (
                            f"Running 2-model Ensemble on {src.name} ({device_label})..."
                            if is_ensemble
                            else f"Separating {src.name} on {device_label}..."
                        ),
                    }
                )
                return self.separator.separate(str(src))

            try:
                output_files = _run_with_precision(precision_mode)
            except (Exception, SystemExit) as exc:
                # Retry once in safe FP32 if FP16/autocast produced NaN/Inf or a CUDA/model-load error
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
                    output_files = _run_with_precision("fp32")
                else:
                    raise

            # In Hybrid (CPU + GPU) mode, keep GPU VRAM tidy after separation finishes
            if resolved_mode == "hybrid" and torch_backend == "cuda":
                import torch
                torch.cuda.empty_cache()

            elapsed = round(time.perf_counter() - t0, 2)

            stems = []
            for f in output_files:
                fpath = Path(f)
                if not fpath.is_absolute():
                    fpath = out_dir / fpath
                stem_name = infer_stem_name(fpath.name)
                stems.append(
                    {
                        "name": stem_name,
                        "filename": fpath.name,
                        "path": str(fpath.resolve()),
                        "size_bytes": fpath.stat().st_size if fpath.exists() else 0,
                    }
                )

            # Sort stems nicely: Vocals first, Instrumental second, then Drums/Bass/Guitar/Piano/Other
            order = {
                "Vocals": 0,
                "Instrumental": 1,
                "Drums": 2,
                "Bass": 3,
                "Guitar": 4,
                "Piano": 5,
                "Other": 6,
            }
            stems.sort(key=lambda s: (order.get(s["name"], 99), s["name"]))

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
                "elapsed_sec": elapsed,
                "output_dir": str(out_dir.resolve()),
                "model_filename": model_filename,
                "device_mode": resolved_mode,
            }
        finally:
            _ACTIVE_REQ_ID = None
            sep_logger.removeHandler(handler)


def infer_stem_name(filename: str) -> str:
    """Extract clean stem label from audio-separator output filename like 'song_(Vocals)_model.wav'."""
    matches = re.findall(r"\(([^()]+)\)", filename)
    known = {
        "vocals": "Vocals",
        "vocal": "Vocals",
        "instrumental": "Instrumental",
        "no_vocals": "Instrumental",
        "drums": "Drums",
        "bass": "Bass",
        "guitar": "Guitar",
        "piano": "Piano",
        "other": "Other",
    }
    for m in matches:
        key = m.strip().lower()
        if key in known:
            return known[key]
    if matches:
        return matches[0].strip().title()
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
