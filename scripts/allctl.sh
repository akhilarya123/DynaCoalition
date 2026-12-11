#!/usr/bin/env bash
# Pause / continue / stop EVERY live run at once, across all pidfiles.
#
#   scripts/allctl.sh status
#   scripts/allctl.sh pause      SIGSTOP  -- instant, free, bit-identical on continue
#   scripts/allctl.sh continue   SIGCONT
#   scripts/allctl.sh stop       SIGTERM+SIGCONT, and DISARMS the queue watcher
#
# WHY THIS EXISTS. Runs are spread over several pidfiles (seeds, extensions,
# each launched separately), and a watcher is usually armed waiting for one
# batch to exit so it can start the next. `stop` on a batch therefore LOOKS
# like "that batch finished" and fires the next batch onto a machine you
# wanted free. This script stops the watcher first, so that cannot happen.
#
# pause keeps the RAM (that is why continuing is free). If you need the
# MEMORY back, use stop -- you lose at most ~25k steps since the last
# checkpoint, about 3-5 minutes of work, and `resume` picks up from there.
set -u
cd "$(dirname "$0")/.."
WATCHER=experiments/.watcher_pid

pids () { find experiments -maxdepth 2 -name '.pids*' 2>/dev/null \
            | xargs -r cat 2>/dev/null | awk '{print $2}' | sort -u; }
live () { for p in $(pids); do kill -0 "$p" 2>/dev/null && echo "$p"; done; }
label () { find experiments -maxdepth 2 -name '.pids*' 2>/dev/null \
            | xargs -r grep -l " $1\$" 2>/dev/null | head -1; }

case "${1:-status}" in
  pause)    n=0; for p in $(live); do kill -STOP "$p" && n=$((n+1)); done
            echo "paused $n run(s). Queue watcher left armed (it waits for EXIT, not pause)."
            echo "resume with: scripts/allctl.sh continue" ;;
  continue) n=0; for p in $(live); do kill -CONT "$p" && n=$((n+1)); done
            echo "continued $n run(s)." ;;
  stop)     if [ -f "$WATCHER" ]; then
              for w in $(cat "$WATCHER"); do
                kill "$w" 2>/dev/null && echo "disarmed queue watcher $w"
              done
              echo "(those would each have launched a further batch)"
            fi
            for p in $(live); do kill -TERM "$p" 2>/dev/null; kill -CONT "$p" 2>/dev/null; done
            for _ in $(seq 30); do [ -z "$(live)" ] && break; sleep 1; done
            echo "stopped. Checkpoints on disk; relaunch with --resume."  ;;
  status)   printf '%-8s %-9s %-7s %s\n' PID STATE RSS RUN
            for p in $(live); do
              st=$(awk '{print $3}' "/proc/$p/stat" 2>/dev/null)
              case "$st" in R|S|D) st=running;; T) st=PAUSED;; *) st=${st:-gone};; esac
              rss=$(awk '/VmRSS/{printf "%.1fG",$2/1048576}' "/proc/$p/status" 2>/dev/null)
              printf '%-8s %-9s %-7s %s\n' "$p" "$st" "$rss" "$(label "$p")"
            done
            [ -z "$(live)" ] && echo "  (nothing running)"
            free -m | awk '/^Mem:/{printf "\nRAM %.1f GB used / %.1f GB available\n",$3/1024,$7/1024}' ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
