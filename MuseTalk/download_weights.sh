#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$SCRIPT_DIR"
mkdir -p models/musetalkV15 models/sd-vae models/whisper models/dwpose models/face-parse-bisent "$ROOT/data/hf-cache"
export HF_HOME="${HF_HOME:-$ROOT/data/hf-cache}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"

# Keep this pinned to the same version as MuseTalk/requirements.txt.
python - <<'PY'
import huggingface_hub
assert huggingface_hub.__version__ == "0.30.2", (
    f"Expected huggingface_hub 0.30.2, found {huggingface_hub.__version__}. "
    "Run the platform setup script again."
)
PY
command -v huggingface-cli >/dev/null 2>&1 || {
  echo "ERROR: huggingface-cli is missing from the active virtual environment."
  exit 1
}

echo "[1/5] Downloading MuseTalk 1.5..."
huggingface-cli download TMElyralab/MuseTalk --local-dir models --include "musetalkV15/musetalk.json" "musetalkV15/unet.pth"

echo "[2/5] Downloading SD VAE (BIN plus optional safetensors)..."
huggingface-cli download stabilityai/sd-vae-ft-mse --local-dir models/sd-vae --include "config.json" "diffusion_pytorch_model.bin" "diffusion_pytorch_model.safetensors"

echo "[3/5] Downloading Whisper tiny..."
huggingface-cli download openai/whisper-tiny --local-dir models/whisper --include "config.json" "pytorch_model.bin" "preprocessor_config.json"

echo "[4/5] Downloading DWPose..."
huggingface-cli download yzd-v/DWPose --local-dir models/dwpose --include "dw-ll_ucoco_384.pth"

echo "[5/5] Downloading face parsing checkpoints..."
if [[ ! -s models/face-parse-bisent/79999_iter.pth ]] || (( $(stat -c%s models/face-parse-bisent/79999_iter.pth) < 40000000 )); then
  rm -f models/face-parse-bisent/79999_iter.pth
  python -m gdown --id 154JgKpzCPW82qINcVieuPH3fZ2e0P812 -O models/face-parse-bisent/79999_iter.pth
fi
if [[ ! -s models/face-parse-bisent/resnet18-5c106cde.pth ]] || (( $(stat -c%s models/face-parse-bisent/resnet18-5c106cde.pth) < 40000000 )); then
  rm -f models/face-parse-bisent/resnet18-5c106cde.pth
  curl -fL --retry 3 https://download.pytorch.org/models/resnet18-5c106cde.pth -o models/face-parse-bisent/resnet18-5c106cde.pth
fi

python "$ROOT/scripts/validate_install.py" --models-only
echo "All required MuseTalk checkpoints are present and pass size checks."
