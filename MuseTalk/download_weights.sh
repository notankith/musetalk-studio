#!/usr/bin/env bash
set -Eeuo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
mkdir -p models/musetalkV15 models/sd-vae models/whisper models/dwpose models/face-parse-bisent ../data/hf-cache
export HF_HOME="${HF_HOME:-$(cd ../data && pwd)/hf-cache}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"

python -m pip install "huggingface_hub[hf_xet]==0.30.2" gdown

echo "Downloading MuseTalk 1.5 weights..."
hf download TMElyralab/MuseTalk --local-dir models --include "musetalkV15/musetalk.json" "musetalkV15/unet.pth"

echo "Downloading SD VAE weights..."
hf download stabilityai/sd-vae-ft-mse --local-dir models/sd-vae --include "config.json" "diffusion_pytorch_model.bin"

echo "Downloading Whisper tiny weights..."
hf download openai/whisper-tiny --local-dir models/whisper --include "config.json" "pytorch_model.bin" "preprocessor_config.json"

echo "Downloading DWPose weights..."
hf download yzd-v/DWPose --local-dir models/dwpose --include "dw-ll_ucoco_384.pth"

echo "Downloading face parsing weights..."
gdown --id 154JgKpzCPW82qINcVieuPH3fZ2e0P812 -O models/face-parse-bisent/79999_iter.pth
curl -L --fail --retry 3 https://download.pytorch.org/models/resnet18-5c106cde.pth -o models/face-parse-bisent/resnet18-5c106cde.pth

echo "All required MuseTalk 1.5 weights are downloaded."
