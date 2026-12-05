@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title MuseTalk Studio

if not exist ".venv\Scripts\python.exe" (
  echo Run setup_windows.bat first.
  pause
  exit /b 1
)
if not exist ".env" (
  copy ".env.example" ".env" >nul
  echo Created .env. Edit LIPSYNC_PASSWORD and run this file again.
  notepad .env
  pause
  exit /b 0
)

for /f "usebackq eol=# tokens=1,* delims==" %%A in (".env") do (
  if not "%%A"=="" set "%%A=%%B"
)
if not defined LIPSYNC_PASSWORD (
  echo ERROR: Set LIPSYNC_PASSWORD in .env before starting.
  pause
  exit /b 1
)

set "PY=%CD%\.venv\Scripts\python.exe"
"%PY%" scripts\validate_install.py
if errorlevel 1 (
  echo.
  echo Runtime validation failed. Run setup_windows.bat to repair the installation.
  pause
  exit /b 1
)

set "PYTHONPATH=%CD%\MuseTalk;%PYTHONPATH%"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
if not defined USE_CUDA set "USE_CUDA=auto"
"%PY%" -m uvicorn main:app --app-dir app --host 127.0.0.1 --port 8890
pause
