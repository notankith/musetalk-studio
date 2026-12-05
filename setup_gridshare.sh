#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
trap 'echo; echo "SETUP FAILED near line $LINENO. Review the error above."; exit 1' ERR

echo "=================================================="
echo "       MuseTalk Studio - Ubuntu NVIDIA Setup"
echo "=================================================="

if [[ ! -f MuseTalk/scripts/inference.py ]]; then
  echo "ERROR: Run this script from the cloned repository root; MuseTalk source is missing."
  exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi is unavailable. Use an NVIDIA GPU machine with a working driver."
  exit 1
fi
nvidia-smi

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "Installing FFmpeg and runtime libraries..."
  if [[ "$(id -u)" -eq 0 ]]; then SUDO=""; else SUDO="sudo"; fi
  $SUDO apt-get update
  $SUDO apt-get install -y python3.10 python3.10-venv ffmpeg git curl build-essential pkg-config libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 libsndfile1
fi

if command -v python3.10 >/dev/null 2>&1; then
  PYTHON_BIN="$(command -v python3.10)"
elif command -v python3 >/dev/null 2>&1 && python3 -c 'import sys; raise SystemExit(0 if sys.version_info[:2] == (3,10) else 1)'; then
  PYTHON_BIN="$(command -v python3)"
else
  echo "ERROR: Python 3.10 is required. Install python3.10 and python3.10-venv."
  exit 1
fi

if [[ ! -d .venv ]]; then "$PYTHON_BIN" -m venv .venv; fi
source .venv/bin/activate
python -m pip install --upgrade pip wheel
python -m pip install "setuptools==80.9.0"

echo "[1/5] Installing CUDA 11.8 PyTorch..."
python -m pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118

echo "[2/5] Installing pinned MuseTalk and Studio dependencies..."
python -m pip install -r MuseTalk/requirements.txt
python -m pip install -r app/requirements.txt

echo "[3/5] Installing OpenMMLab..."
python -m pip install openmim
python -m mim install mmengine
python -m mim install "mmcv==2.0.1"
python -m mim install "mmdet==3.1.0"
python -m mim install "mmpose==1.1.0"

echo "[4/5] Downloading weights to MuseTalk/models..."
bash MuseTalk/download_weights.sh

echo "[5/5] Validating the complete runtime..."
python scripts/validate_install.py --require-cuda

mkdir -p data/jobs logs
if [[ ! -f .env ]]; then
  read -r -p "Studio username [ankith]: " STUDIO_USER
  STUDIO_USER="${STUDIO_USER:-ankith}"
  while [[ -z "${STUDIO_PASSWORD:-}" ]]; do
    read -r -s -p "Choose a Studio password: " STUDIO_PASSWORD
    echo
    [[ -n "$STUDIO_PASSWORD" ]] || echo "Password cannot be empty."
  done
  printf 'LIPSYNC_USER=%q\nLIPSYNC_PASSWORD=%q\nUSE_CUDA=auto\nMUSE_TALK_ROOT=%q\nJOBS_ROOT=%q\nJOBS_FILE=%q\n' \
    "$STUDIO_USER" "$STUDIO_PASSWORD" "$ROOT/MuseTalk" "$ROOT/data/jobs" "$ROOT/data/jobs.json" > .env
  chmod 600 .env
  unset STUDIO_PASSWORD
fi

echo
echo "SETUP COMPLETE. Next run: ./start_gridshare.sh"
