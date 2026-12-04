@echo off
setlocal
cd /d "%~dp0"
title MuseTalk Studio - Windows GPU Setup
echo.
echo ============================================
echo       MuseTalk Studio - Windows Setup
echo ============================================
echo.
where py >nul 2>nul
if errorlevel 1 (
  echo Python launcher not found. Install Python 3.10 x64 and tick Add Python to PATH.
  pause
  exit /b 1
)
where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo FFmpeg not found. Install with: winget install Gyan.FFmpeg
  echo Reopen Command Prompt and run this file again.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  py -3.10 -m venv .venv
  if errorlevel 1 goto :error
)
call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto :error
echo Installing PyTorch 2.0.1 with CUDA 11.8 wheels...
pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
if errorlevel 1 goto :error
echo Installing MuseTalk Python dependencies...
pip install -r MuseTalk\requirements.txt
if errorlevel 1 goto :error
echo Installing MMLab dependencies...
pip install openmim
if errorlevel 1 goto :error
mim install mmengine
if errorlevel 1 goto :error
mim install "mmcv==2.0.1"
if errorlevel 1 goto :error
mim install "mmdet==3.1.0"
if errorlevel 1 goto :error
mim install "mmpose==1.1.0"
if errorlevel 1 goto :error
echo Installing UI dependencies...
pip install -r app\requirements.txt
if errorlevel 1 goto :error
echo Checking CUDA and GPU...
python -c "import torch; print('PyTorch:',torch.__version__); print('CUDA available:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT DETECTED - check NVIDIA driver')"
if errorlevel 1 goto :error
echo Downloading model weights. This takes several GB of disk space.
call MuseTalk\download_weights.bat
if errorlevel 1 goto :error
if not exist ".env" copy ".env.example" ".env" >nul
echo.
echo Setup completed. Edit .env and change LIPSYNC_PASSWORD, then run start_windows.bat.
pause
exit /b 0
:error
echo.
echo SETUP FAILED. Copy the first error shown above.
pause
exit /b 1
