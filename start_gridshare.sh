#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [ ! -x .venv/bin/python ]; then
  echo "Run ./setup_gridshare.sh first."
  exit 1
fi
if [ ! -f .env ]; then
  echo "Missing .env. Run ./setup_gridshare.sh first."
  exit 1
fi
if [ ! -s MuseTalk/models/musetalkV15/unet.pth ]; then
  echo "MuseTalk weights are missing. Run ./setup_gridshare.sh first."
  exit 1
fi

set -a
source .env
set +a

export PYTHONPATH="$ROOT/MuseTalk"
export USE_CUDA="${USE_CUDA:-auto}"
export MUSE_TALK_ROOT="${MUSE_TALK_ROOT:-$ROOT/MuseTalk}"
export JOBS_ROOT="${JOBS_ROOT:-$ROOT/data/jobs}"
export JOBS_FILE="${JOBS_FILE:-$ROOT/data/jobs.json}"
export HF_HOME="$ROOT/data/hf-cache"
export TORCH_HOME="$ROOT/data/torch-cache"
export PYTHONUNBUFFERED=1

mkdir -p logs data/jobs

if [ -f logs/studio.pid ] && kill -0 "$(cat logs/studio.pid)" 2>/dev/null; then
  echo "MuseTalk Studio is already running (PID $(cat logs/studio.pid))."
else
  if command -v ss >/dev/null 2>&1 && ss -ltn | grep -q ':8890 '; then
    echo "ERROR: Port 8890 is already in use by another process."
    exit 1
  fi
  nohup .venv/bin/python -m uvicorn main:app --app-dir app --host 0.0.0.0 --port 8890 \
    >> logs/studio.log 2>&1 &
  echo $! > logs/studio.pid
fi

echo "Waiting for MuseTalk Studio health check..."
for attempt in $(seq 1 40); do
  if curl -fsS http://127.0.0.1:8890/health; then
    echo
    break
  fi
  if ! kill -0 "$(cat logs/studio.pid)" 2>/dev/null; then
    echo "ERROR: Studio process exited. Recent log:"
    tail -n 80 logs/studio.log || true
    exit 1
  fi
  sleep 2
done

if ! curl -fsS http://127.0.0.1:8890/health >/dev/null; then
  echo "ERROR: Studio did not become healthy. Recent log:"
  tail -n 80 logs/studio.log || true
  exit 1
fi

echo
echo "MuseTalk Studio is running on port 8890."
echo "GridShare public URL:"
echo "https://relay.gridshare.in/proxy/INSTANCE_ID/8890/"
echo "Replace INSTANCE_ID with the instance ID shown in your GridShare dashboard."
echo "The instance must expose port 8890. Sign in with the credentials saved in .env."
echo
echo "Logs: tail -f logs/studio.log"
echo "Stop: ./stop_gridshare.sh"
