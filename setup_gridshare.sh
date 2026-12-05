#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

trap 'echo; echo "SETUP FAILED near line $LINENO. Review the error above."; exit 1' ERR

echo "=================================================="
echo "          MuseTalk Studio - GridShare GPU"
echo "=================================================="

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi is not available. Confirm you launched an NVIDIA GPU instance."
  exit 1
fi
nvidia-smi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Installing FFmpeg..."
  if [ "$(id -u)" -eq 0 ]; then
    apt-get update
    apt-get install -y ffmpeg git curl build-essential pkg-config libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 libsndfile1
  elif command -v sudo >/dev/null 2>&1; then
    sudo apt-get update
    sudo apt-get install -y ffmpeg git curl build-essential pkg-config libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 libsndfile1
  else
    echo "ERROR: FFmpeg is missing and apt/sudo is unavailable."
    exit 1
  fi
fi

if command -v python3.10 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3.10)"
elif command -v python3 >/dev/null 2>&1 && python3 -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3,10) else 1)'; then
  PYTHON_BIN="$(command -v python3)"
else
  echo "ERROR: Python 3.10 is required by this pinned MuseTalk environment."
  echo "The GridShare PyTorch + Jupyter image should provide a compatible Python."
  echo "Detected interpreters:"
  command -v python3 || true
  python3 --version 2>/dev/null || true
  exit 1
fi

echo "Using Python: $("$PYTHON_BIN" --version)"
if [ ! -d MuseTalk ] || [ ! -f MuseTalk/scripts/inference.py ]; then
  echo "ERROR: Run this script from the cloned musetalk-studio repository root."
  exit 1
fi

if [ ! -d .venv ]; then
  "$PYTHON_BIN" -m venv .venv
fi
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

echo
echo "[1/6] Installing the pinned CUDA-enabled PyTorch stack..."
python -m pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118

echo
echo "[2/6] Installing MuseTalk dependencies..."
python -m pip install -r MuseTalk/requirements.txt

echo
echo "[3/6] Installing compatible OpenMMLab dependencies..."
python -m pip install openmim
mim install mmengine
mim install "mmcv==2.0.1"
mim install "mmdet==3.1.0"
mim install "mmpose==1.1.0"

echo
echo "[4/6] Installing MuseTalk Studio web application dependencies..."
python -m pip install -r app/requirements.txt

echo
echo "[5/6] Verifying CUDA..."
python - <<'PY'
import sys
import torch
print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("PyTorch CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available inside this GridShare instance. Check its GPU assignment and NVIDIA driver.")
print("GPU:", torch.cuda.get_device_name(0))
print("VRAM (GiB):", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))
PY

echo
echo "[6/6] Downloading MuseTalk model weights..."
bash MuseTalk/download_weights.sh

required_files=(
  "MuseTalk/models/musetalkV15/unet.pth"
  "MuseTalk/models/musetalkV15/musetalk.json"
  "MuseTalk/models/sd-vae/config.json"
  "MuseTalk/models/sd-vae/diffusion_pytorch_model.bin"
  "MuseTalk/models/whisper/config.json"
  "MuseTalk/models/whisper/pytorch_model.bin"
  "MuseTalk/models/whisper/preprocessor_config.json"
  "MuseTalk/models/dwpose/dw-ll_ucoco_384.pth"
  "MuseTalk/models/face-parse-bisent/79999_iter.pth"
  "MuseTalk/models/face-parse-bisent/resnet18-5c106cde.pth"
)
for file in "${required_files[@]}"; do
  if [ ! -s "$file" ]; then
    echo "ERROR: Required model file is missing or empty: $file"
    exit 1
  fi
done

mkdir -p data/jobs logs
if [ ! -f .env ]; then
  echo
  echo "Create the Studio login used by the public browser link."
  read -r -p "Username [ankith]: " STUDIO_USER
  STUDIO_USER="${STUDIO_USER:-ankith}"
  while [ -z "${STUDIO_PASSWORD:-}" ]; do
    read -r -s -p "Choose a password: " STUDIO_PASSWORD
    echo
    if [ -z "$STUDIO_PASSWORD" ]; then
      echo "Password cannot be empty."
    fi
  done
  printf 'LIPSYNC_USER=%q\nLIPSYNC_PASSWORD=%q\nUSE_CUDA=auto\nMUSE_TALK_ROOT=%q\nJOBS_ROOT=%q\nJOBS_FILE=%q\n' \
    "$STUDIO_USER" "$STUDIO_PASSWORD" "$ROOT/MuseTalk" "$ROOT/data/jobs" "$ROOT/data/jobs.json" > .env
  chmod 600 .env
  unset STUDIO_PASSWORD
fi

echo
echo "=================================================="
echo "SETUP COMPLETE"
echo "=================================================="
echo "Next: ./start_gridshare.sh"
echo "Make sure port 8890 is added to this GridShare instance's exposed ports."
