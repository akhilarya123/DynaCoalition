#!/usr/bin/env bash
# Re-snapshot every run into results/ on a timer, so a finished run is persisted
# whether or not anyone is watching.  Idempotent: it just re-copies three small
# files per run.  Start with:  nohup scripts/archive_daemon.sh >/dev/null 2>&1 &
set -u
cd "$(dirname "$0")/.."
while true; do
  bash scripts/archive_run.sh --all > results/.last_sync 2>&1 || true
  date -Is >> results/.last_sync
  sleep 300
done
