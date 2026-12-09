"""
UTWO UVR Studio — Persistent CUDA Audio Separation Worker
Communicates with the Rust desktop host over JSON Lines (stdin -> stdout).
All third-party logs are redirected to stderr so stdout stays strictly valid JSON.
"""

from __future__ import annotations

import faulthandler
import gc
import json
import logging
import os
import re
import shutil
import sys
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
_REAL_STDOUT = sys.stdout
_REAL_STDERR = sys.stderr
_ACTIVE_REQ_ID: int | None = None
_ACTIVE_STAGE: str = "separating"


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
                            "message": f"{'Downloading model' if stage == 'downloading' else 'Separating on GPU'}: {detail[:120]}",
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
        bin_dir.mkdir(parents=True, exist_ok=True)
        dst = bin_dir / "ffmpeg.exe"
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
        os.environ["FFMPEG_BINARY"] = str(dst)
        return str(dst)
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
    import urllib.request

    part = dst.with_name(dst.name + ".part")
    with urllib.request.urlopen(url) as resp, open(part, "wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    part.replace(dst)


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
    import urllib.request

    with urllib.request.urlopen(url) as resp:
        return resp.read().decode("utf-8").replace("\r\n", "\n")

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


def cuda_precision(model_names: list[str]) -> str:
    if SAFE_GPU:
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
        self._gpu_tuned = False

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
                # Zero-loss Tensor Core acceleration for RTX 30/40/50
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
        import audio_separator

        backend, gpu_name, vram_mb = self._detect_hardware()
        cuda_ok = backend == "cuda"

        presets = []
        for p in CURATED_PRESETS:
            mf = p["model_filename"]
            parts = mf[len("ensemble:"):].split("+") if mf.startswith("ensemble:") else [mf]
            paths = [self.models_dir / name for name in parts]
            all_exist = all(mp.exists() for mp in paths)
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
            "vram_mb": vram_mb,
            "cpu_threads": os.cpu_count() or 4,
            "torch_version": torch.__version__,
            "audio_separator_version": getattr(audio_separator, "__version__", "unknown"),
            "ffmpeg_path": FFMPEG_PATH,
            "models_dir": str(self.models_dir),
            "loaded_model": (
                " + ".join(self.loaded_model)
                if isinstance(self.loaded_model, list)
                else self.loaded_model
            ),
            "presets": presets,
        }

    def warmup(self, model_filename: str, output_dir: str) -> dict[str, Any]:
        """Silently pre-loads an already-cached model into GPU VRAM for 0.0s first-click latency."""
        from audio_separator.separator import Separator

        self._tune_gpu_runtime()
        backend, _, _ = self._detect_hardware()
        if backend != "cuda":
            return {"warmed": False, "reason": "non-cuda"}
        if model_filename.startswith("ensemble:"):
            return {"warmed": False, "reason": "ensemble-skip"}
        if not (self.models_dir / model_filename).exists():
            return {"warmed": False, "reason": "not-cached"}
        if self.loaded_model == model_filename and self.separator is not None:
            return {"warmed": True, "already_loaded": True}

        precision_mode = cuda_precision([model_filename])
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        self.separator = Separator(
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
        _register_custom_models()
        ensure_custom_model_files(self.models_dir, [model_filename])
        self.separator.load_model(model_filename=model_filename)
        self.loaded_format = "WAV"
        self.loaded_output_dir = output_dir
        self.loaded_precision_mode = precision_mode
        self.loaded_model = model_filename
        return {"warmed": True, "model": model_filename}

    def unload(self) -> None:
        import torch

        self.separator = None
        self.loaded_model = None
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
    ) -> dict[str, Any]:
        from audio_separator.separator import Separator

        src = Path(input_path)
        if not src.exists():
            raise FileNotFoundError(f"Input file not found: {input_path}")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        emit(
            {
                "type": "progress",
                "id": req_id,
                "stage": "loading",
                "percent": 5.0,
                "message": f"Preparing {model_filename} on GPU...",
            }
        )

        # Attach progress log handler + active tqdm tracker
        global _ACTIVE_REQ_ID, _ACTIVE_STAGE
        _ACTIVE_REQ_ID = req_id
        _ACTIVE_STAGE = "loading"
        sep_logger = logging.getLogger("audio_separator")
        handler = ProgressLogHandler(req_id)
        handler.setFormatter(logging.Formatter("%(message)s"))
        sep_logger.addHandler(handler)

        try:
            self._tune_gpu_runtime()
            backend, _, _ = self._detect_hardware()
            is_ensemble = model_filename.startswith("ensemble:")
            model_spec: str | list[str] = (
                model_filename[len("ensemble:"):].split("+")
                if is_ensemble
                else model_filename
            )
            model_names = model_spec if isinstance(model_spec, list) else [model_spec]
            if backend == "cuda":
                precision_mode = cuda_precision(model_names)
            else:
                # DirectML & CPU stay in safe FP32 to prevent NaN/driver issues
                precision_mode = "fp32"
            use_sf = output_format.upper() in ("WAV", "FLAC")
            use_dml = backend == "directml"

            need_reinit = (
                self.separator is None
                or self.loaded_format != output_format
                or self.loaded_precision_mode != precision_mode
                or (is_ensemble != (isinstance(self.loaded_model, list)))
            )
            need_reload_model = need_reinit or (self.loaded_model != model_spec)

            if need_reinit:
                if self.separator is not None:
                    self.unload()
                self.separator = Separator(
                    log_level=logging.INFO,
                    model_file_dir=str(self.models_dir),
                    output_dir=str(out_dir),
                    output_format=output_format,
                    output_single_stem=single_stem,
                    normalization_threshold=0.99,
                    sample_rate=sample_rate,
                    use_autocast=(precision_mode == "autocast"),
                    use_native_fp16=(precision_mode == "native_fp16"),
                    use_directml=use_dml,
                    use_soundfile=use_sf,
                    ensemble_algorithm="avg_wave" if is_ensemble else None,
                )
                self.loaded_format = output_format
                self.loaded_output_dir = str(out_dir)
                self.loaded_precision_mode = precision_mode
                self.loaded_model = None
            else:
                # Keep model hot in RTX VRAM across different songs/folders!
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
                            f"Loading {label} into RTX VRAM..."
                            if all_cached
                            else f"Downloading SOTA model(s) {label} (first time only)..."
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
                        f"Running 2-model Ensemble on {src.name}..."
                        if is_ensemble
                        else f"Separating {src.name} with {model_filename}..."
                    ),
                }
            )

            output_files = self.separator.separate(str(src))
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
