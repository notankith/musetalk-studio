@echo off
setlocal
cd /d "%~dp0"
set "HF_HOME=%CD%\..\data\hf-cache"
set "HF_ENDPOINT=https://huggingface.co"
python -m pip install --upgrade "huggingface_hub[hf_xet]" gdown
if errorlevel 1 exit /b 1
mkdir models\musetalkV15 2>nul
mkdir models\sd-vae 2>nul
mkdir models\whisper 2>nul
mkdir models\dwpose 2>nul
mkdir models\face-parse-bisent 2>nul
echo Downloading MuseTalk 1.5...
hf download TMElyralab/MuseTalk --local-dir models --include "musetalkV15/musetalk.json" "musetalkV15/unet.pth"
if errorlevel 1 exit /b 1
echo Downloading SD VAE...
hf download stabilityai/sd-vae-ft-mse --local-dir models\sd-vae --include "config.json" "diffusion_pytorch_model.bin"
if errorlevel 1 exit /b 1
echo Downloading Whisper tiny...
hf download openai/whisper-tiny --local-dir models\whisper --include "config.json" "pytorch_model.bin" "preprocessor_config.json"
if errorlevel 1 exit /b 1
echo Downloading DWPose...
hf download yzd-v/DWPose --local-dir models\dwpose --include "dw-ll_ucoco_384.pth"
if errorlevel 1 exit /b 1
echo Downloading face parsing weights...
gdown --id 154JgKpzCPW82qINcVieuPH3fZ2e0P812 -O models\face-parse-bisent\79999_iter.pth
if errorlevel 1 exit /b 1
curl -L --fail https://download.pytorch.org/models/resnet18-5c106cde.pth -o models\face-parse-bisent\resnet18-5c106cde.pth
if errorlevel 1 exit /b 1
echo All required model weights downloaded.
endlocal
