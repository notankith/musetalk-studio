@echo off
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul
title MuseTalk Studio - Windows GPU Setup

echo.
echo ============================================
echo       MuseTalk Studio - Windows Setup
echo ============================================
echo.

where py >nul 2>nul
if errorlevel 1 (
  echo ERROR: Install Python 3.10 x64 and enable the Python launcher.
  goto :error
)
py -3.10 -c "import sys; assert sys.version_info[:2] == (3,10)" >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python 3.10 is required. Python 3.12 is not supported by this pinned stack.
  goto :error
)
where ffmpeg >nul 2>nul
if errorlevel 1 (
  echo ERROR: FFmpeg missing. Install: winget install Gyan.FFmpeg
  goto :error
)
where ffprobe >nul 2>nul
if errorlevel 1 (
  echo ERROR: ffprobe missing. Reinstall FFmpeg and ensure its bin folder is on PATH.
  goto :error
)
if not exist "MuseTalk\scripts\inference.py" (
  echo ERROR: MuseTalk source tree is incomplete. Clone the full repository again.
  goto :error
)

if not exist ".venv\Scripts\python.exe" (
  py -3.10 -m venv .venv
  if errorlevel 1 goto :error
)
call ".venv\Scripts\activate.bat"
set "PY=%CD%\.venv\Scripts\python.exe"
"%PY%" -m pip install --upgrade pip wheel
if errorlevel 1 goto :error
"%PY%" -m pip install "setuptools==80.9.0"
if errorlevel 1 goto :error

echo Installing the supported PyTorch CUDA 11.8 stack...
"%PY%" -m pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 --index-url https://download.pytorch.org/whl/cu118
if errorlevel 1 goto :error

echo Installing pinned MuseTalk dependencies...
"%PY%" -m pip install -r MuseTalk\requirements.txt
if errorlevel 1 goto :error
"%PY%" -m pip install -r app\requirements.txt
if errorlevel 1 goto :error

echo Installing OpenMMLab dependencies...
"%PY%" -m pip install openmim
if errorlevel 1 goto :error
"%CD%\.venv\Scripts\mim.exe" install "mmengine==0.10.7"
if errorlevel 1 goto :error
"%CD%\.venv\Scripts\mim.exe" install "mmcv==2.0.1"
if errorlevel 1 goto :error
"%CD%\.venv\Scripts\mim.exe" install "mmdet==3.1.0"
if errorlevel 1 goto :error
"%CD%\.venv\Scripts\mim.exe" install "mmpose==1.1.0"
if errorlevel 1 goto :error

echo Downloading model weights into MuseTalk\models...
call MuseTalk\download_weights.bat
if errorlevel 1 goto :error

echo Validating models, Python packages, FFmpeg and CUDA...
"%PY%" scripts\validate_install.py --require-cuda
if errorlevel 1 goto :error

if not exist ".env" copy ".env.example" ".env" >nul
echo.
echo SETUP COMPLETE.
echo Edit .env and set a private LIPSYNC_PASSWORD, then run start_windows.bat.
pause
exit /b 0

:error
echo.
echo SETUP FAILED. Copy the first error shown above.
pause
exit /b 1
