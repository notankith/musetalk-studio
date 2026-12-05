@echo off
setlocal EnableExtensions
pushd "%~dp0"
title MuseTalk - Download and Validate Model Weights

if not exist "models" mkdir "models"
if not exist "models\musetalkV15" mkdir "models\musetalkV15"
if not exist "models\sd-vae" mkdir "models\sd-vae"
if not exist "models\whisper" mkdir "models\whisper"
if not exist "models\dwpose" mkdir "models\dwpose"
if not exist "models\face-parse-bisent" mkdir "models\face-parse-bisent"
if not exist "..\data\hf-cache" mkdir "..\data\hf-cache"

for %%I in ("%CD%\..\data\hf-cache") do set "HF_HOME=%%~fI"
set "HF_ENDPOINT=https://huggingface.co"

echo Checking the pinned Hugging Face CLI...
python -c "import huggingface_hub; assert huggingface_hub.__version__ == '0.30.2', huggingface_hub.__version__"
if errorlevel 1 (
  echo Installing the compatible huggingface_hub 0.30.2 and gdown...
  python -m pip install "huggingface_hub[hf_xet]==0.30.2" "gdown==5.2.0"
  if errorlevel 1 goto :error
)
where huggingface-cli >nul 2>nul
if errorlevel 1 (
  echo ERROR: huggingface-cli was not installed in the active Python environment.
  goto :error
)

echo.
echo [1/5] Downloading MuseTalk 1.5...
huggingface-cli download TMElyralab/MuseTalk --local-dir models --include "musetalkV15/musetalk.json" "musetalkV15/unet.pth"
if errorlevel 1 goto :error

echo.
echo [2/5] Downloading SD VAE (BIN plus optional safetensors)...
huggingface-cli download stabilityai/sd-vae-ft-mse --local-dir models\sd-vae --include "config.json" "diffusion_pytorch_model.bin" "diffusion_pytorch_model.safetensors"
if errorlevel 1 goto :error

echo.
echo [3/5] Downloading Whisper tiny...
huggingface-cli download openai/whisper-tiny --local-dir models\whisper --include "config.json" "pytorch_model.bin" "preprocessor_config.json"
if errorlevel 1 goto :error

echo.
echo [4/5] Downloading DWPose...
huggingface-cli download yzd-v/DWPose --local-dir models\dwpose --include "dw-ll_ucoco_384.pth"
if errorlevel 1 goto :error

echo.
echo [5/5] Downloading face parsing checkpoints...
python -c "import os,sys; sys.exit(0 if os.path.isfile(sys.argv[1]) and os.path.getsize(sys.argv[1]) >= 40000000 else 1)" "models\face-parse-bisent\79999_iter.pth"
if errorlevel 1 (
  del /q "models\face-parse-bisent\79999_iter.pth" 2>nul
  python -m gdown --id 154JgKpzCPW82qINcVieuPH3fZ2e0P812 -O "models\face-parse-bisent\79999_iter.pth"
  if errorlevel 1 goto :error
)
python -c "import os,sys; sys.exit(0 if os.path.isfile(sys.argv[1]) and os.path.getsize(sys.argv[1]) >= 40000000 else 1)" "models\face-parse-bisent\resnet18-5c106cde.pth"
if errorlevel 1 (
  del /q "models\face-parse-bisent\resnet18-5c106cde.pth" 2>nul
  curl.exe -L --fail --retry 3 https://download.pytorch.org/models/resnet18-5c106cde.pth -o "models\face-parse-bisent\resnet18-5c106cde.pth"
  if errorlevel 1 goto :error
)
echo.
echo Validating every required model in the actual MuseTalk models directory...
python "..\scripts\validate_install.py" --models-only
if errorlevel 1 goto :error

echo.
echo All required model checkpoints are present and pass size checks.
popd
exit /b 0

:error
echo.
echo MODEL DOWNLOAD OR VALIDATION FAILED.
echo Check the first error above. Do not start Studio until this is fixed.
popd
exit /b 1
