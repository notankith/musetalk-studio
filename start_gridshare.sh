#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ ! -x .venv/bin/python || ! -f .env ]]; then
  echo "Run ./setup_gridshare.sh first."
  exit 1
fi
set -a
source .env
set +a

export PYTHONPATH="$ROOT/MuseTalk${PYTHONPATH:+:$PYTHONPATH}"
export USE_CUDA="${USE_CUDA:-auto}"
export MUSE_TALK_ROOT="${MUSE_TALK_ROOT:-$ROOT/MuseTalk}"
export JOBS_ROOT="${JOBS_ROOT:-$ROOT/data/jobs}"
export JOBS_FILE="${JOBS_FILE:-$ROOT/data/jobs.json}"
export HF_HOME="$ROOT/data/hf-cache"
export TORCH_HOME="$ROOT/data/torch-cache"
export PYTHONUNBUFFERED=1
export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

if [[ -z "${LIPSYNC_PASSWORD:-}" ]]; then
  echo "ERROR: LIPSYNC_PASSWORD is empty in .env."
  exit 1
fi
.venv/bin/python scripts/validate_install.py
mkdir -p logs data/jobs

if [[ -f logs/studio.pid ]] && kill -0 "$(cat logs/studio.pid)" 2>/dev/null; then
  echo "MuseTalk Studio is already running (PID $(cat logs/studio.pid))."
else
  if command -v ss >/dev/null 2>&1 && ss -ltn | grep -qE 'LISTEN.+:8890([[:space:]]|$)'; then
    echo "ERROR: Port 8890 is already in use."
    exit 1
  fi
  nohup .venv/bin/python -m uvicorn main:app --app-dir app --host 0.0.0.0 --port 8890 >> logs/studio.log 2>&1 &
  echo $! > logs/studio.pid
fi

echo "Waiting for the Studio health endpoint..."
healthy=0
for attempt in $(seq 1 40); do
  if curl -fsS http://127.0.0.1:8890/health >/dev/null; then healthy=1; break; fi
  if ! kill -0 "$(cat logs/studio.pid)" 2>/dev/null; then break; fi
  sleep 2
done
if [[ "$healthy" -ne 1 ]]; then
  echo "ERROR: Studio failed to become healthy. Recent log:"
  tail -n 100 logs/studio.log || true
  exit 1
fi

echo "MuseTalk Studio is healthy on port 8890."
echo "Logs: tail -f logs/studio.log"
echo "Stop: ./stop_gridshare.sh"
