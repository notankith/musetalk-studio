@echo off
setlocal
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
call ".venv\Scripts\activate.bat"
for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
  if not "%%A"=="" if not "%%A:~0,1"=="#" set "%%A=%%B"
)
set PYTHONPATH=%CD%\MuseTalk
set USE_CUDA=auto
python -m uvicorn main:app --app-dir app --host 127.0.0.1 --port 8890
pause
