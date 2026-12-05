#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [ ! -f logs/studio.pid ]; then
  echo "No Studio PID file found."
  exit 0
fi
PID="$(cat logs/studio.pid)"
if kill -0 "$PID" 2>/dev/null; then
  kill "$PID"
  for _ in $(seq 1 15); do
    kill -0 "$PID" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$PID" 2>/dev/null; then
    kill -9 "$PID"
  fi
  echo "Stopped MuseTalk Studio (PID $PID)."
else
  echo "Studio process is not running."
fi
rm -f logs/studio.pid
