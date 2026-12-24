#!/usr/bin/env bash
set -euo pipefail

APP_SUPPORT_DIR="${HOME}/Library/Application Support/UTWO UVR Studio"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ -f "${SCRIPT_DIR}/worker/pyproject-macos.toml" ]; then
  BASE_DIR="${SCRIPT_DIR}"
elif [ -f "${APP_SUPPORT_DIR}/worker/pyproject-macos.toml" ]; then
  BASE_DIR="${APP_SUPPORT_DIR}"
else
  BASE_DIR="${SCRIPT_DIR}"
fi

WORKER_DIR="${BASE_DIR}/worker"
mkdir -p "${WORKER_DIR}"

if [ -f "${WORKER_DIR}/pyproject-macos.toml" ]; then
  cp "${WORKER_DIR}/pyproject-macos.toml" "${WORKER_DIR}/pyproject.toml"
fi

echo "=================================================================="
echo "  UTWO UVR Studio - macOS AI Engine Setup"
echo "=================================================================="
echo "Worker directory: ${WORKER_DIR}"
echo "Architecture:     $(uname -m)"
echo ""

UV_BIN=""
for cand in \
  "${BASE_DIR}/tools/uv" \
  "/Applications/UTWO UVR Studio.app/Contents/Resources/tools/uv" \
  "${HOME}/.local/bin/uv" \
  "${HOME}/.cargo/bin/uv" \
  "/opt/homebrew/bin/uv" \
  "/usr/local/bin/uv"; do
  if [ -x "${cand}" ]; then
    UV_BIN="${cand}"
    break
  fi
done

if [ -z "${UV_BIN}" ]; then
  if command -v uv >/dev/null 2>&1; then
    UV_BIN="$(command -v uv)"
  else
    echo "[*] Installing uv package manager..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
    UV_BIN="$(command -v uv)"
  fi
fi

unset VIRTUAL_ENV PYTHONHOME PYTHONPATH UV_PROJECT_ENVIRONMENT
export PYTHONUTF8=1
export PYTHONNOUSERSITE=1
export UV_LINK_MODE=copy
export UV_NATIVE_TLS=true

rm -f "${WORKER_DIR}/uv.lock"

# The app ships this wheel; a source checkout builds it once (needs Xcode Command Line Tools).
if ! ls "${WORKER_DIR}"/wheels/diffq-*.whl >/dev/null 2>&1; then
  echo "[*] Building diffq wheel..."
  ARCHFLAGS="-arch arm64 -arch x86_64" _PYTHON_HOST_PLATFORM=macosx-11.0-universal2 MACOSX_DEPLOYMENT_TARGET=11.0 \
    "${UV_BIN}" run --no-project --python 3.11 --managed-python --with pip \
    python -m pip wheel --no-deps diffq==0.2.4 -w "${WORKER_DIR}/wheels"
fi

echo "[*] Syncing Python 3.11 + PyTorch + audio-separator..."
"${UV_BIN}" sync --directory "${WORKER_DIR}" --python 3.11 --managed-python

echo "[*] Verifying AI runtime..."
PYTORCH_ENABLE_MPS_FALLBACK=1 "${WORKER_DIR}/.venv/bin/python" -c \
  "import torch, audio_separator, soundfile, imageio_ffmpeg; print('[OK] torch', torch.__version__, 'mps:', hasattr(torch.backends, 'mps') and torch.backends.mps.is_available())"

if [ -f "${WORKER_DIR}/pyproject.toml" ]; then
  cp "${WORKER_DIR}/pyproject.toml" "${WORKER_DIR}/.venv/.utwo-pyproject-stamp"
fi

echo ""
echo "[OK] Setup complete! You can now open UTWO UVR Studio."
