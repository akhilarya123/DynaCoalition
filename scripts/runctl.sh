#!/usr/bin/env bash
# Start / pause / stop / resume the 3.38 observability ladder.
#
#   scripts/runctl.sh start      launch all four arms
#   scripts/runctl.sh status     where each arm is
#   scripts/runctl.sh pause      SIGSTOP -- freeze in place, nothing lost, instant
#   scripts/runctl.sh continue   SIGCONT -- unfreeze
#   scripts/runctl.sh stop       SIGTERM -- for shutdown/travel; resume later
#   scripts/runctl.sh resume     relaunch every arm from its latest checkpoint
#
# PAUSE vs STOP. `pause` freezes the processes; they hold their RAM and their
# replay buffers, so continuing is free and bit-identical. Use it to borrow the
# CPU for an hour. It does NOT survive a reboot. `stop` ends the processes --
# use it before powering off or travelling; `resume` picks up from the last
# checkpoint, losing at most the steps since then (~50k, about 8 minutes).
# Resume restores agent, mixer, targets, optimizer, step count, clock and RNG;
# only the replay buffer refills from scratch (loop.py save_checkpoint).
#
# PIDs live in a file rather than being matched with pkill -f: the zsh wrapper's
# argv contains the whole command text, so a -f pattern matches the shell doing
# the matching and kills it (exit 144). That has cost a session twice.
set -u
cd "$(dirname "$0")/.."
REPO=$PWD
PY=$REPO/.venv/bin/python
# Overridable so a second ladder can reuse this script without a fork:
#   ENVCFG=... ROOT=... scripts/runctl.sh start
ENVCFG=${ENVCFG:-configs/env/transport_coalition_v4_obs.yaml}
ROOT=${ROOT:-experiments/obs_v4}
PIDFILE=${PIDFILE:-$ROOT/.pids}
ARMS=${ARMS:-"qmix oracle uniform_s full"}
STEPS=${STEPS:-4000000}
# Arms listed here launch with --resume (pick up from their latest checkpoint)
# while the rest start fresh. Lets one ladder mix a continued arm with new ones.
RESUME_ARMS=${RESUME_ARMS:-}
# Seed for every arm in this invocation. Run dirs are named <algo>_n<N>_s<SEED>,
# so several seeds can share a ROOT without colliding; the LOGS would collide,
# so they carry the seed too.
SEED=${SEED:-0}
ENVS=${ENVS:-64}

# Per-arm thread weights. `full` carries the GNN and is the slowest arm by far
# (90 st/s vs qmix's 235 on the 3.38 ladder), so an even 4/4/4/4 split means
# three arms idle for hours waiting on it. Weighting pulls the slowest arm in
# from ~12.3h to ~10h without changing the total thread budget of 16.
threads_for () {
  case "$1" in
    full*)      echo "${TH_FULL:-5}" ;;
    oracle*)    echo "${TH_ORACLE:-4}" ;;
    uniform_s*) echo "${TH_UNIFORM:-4}" ;;
    *)         echo "${TH_QMIX:-3}" ;;
  esac
}

pids () { [ -f "$PIDFILE" ] && cut -d' ' -f2 "$PIDFILE" || true; }
live () { for p in $(pids); do kill -0 "$p" 2>/dev/null && echo "$p"; done; }

launch () {                      # $1 = algo, $2 = extra flags
  local algo=$1 extra=${2:-}
  mkdir -p "$ROOT"
  # Threads are read ONCE at process start, so the count is fixed for the run's
  # lifetime; freeing threads later does not speed a live process up.
  local nt; nt=$(threads_for "$algo")
  OMP_NUM_THREADS=$nt MKL_NUM_THREADS=$nt TORCH_NUM_THREADS=$nt \
  setsid nohup "$PY" scripts/train.py \
      --env "$ENVCFG" --algo "configs/algo/${algo}.yaml" \
      --total-env-steps "$STEPS" --num-envs "$ENVS" \
      --run-root "$ROOT/$algo" --seed "$SEED" $extra \
      >> "$ROOT/${algo}_s${SEED}.log" 2>&1 < /dev/null &
  echo "$algo $!" >> "$PIDFILE"
  printf '  %-10s pid %-8s %2s thr seed %s -> %s\n' "$algo" "$!" "$nt" "$SEED" "$ROOT/${algo}_s${SEED}.log"
}

case "${1:-status}" in
  start|resume)
    extra=""; [ "$1" = resume ] && extra="--resume"
    [ "$1" = start ] && [ -n "$(live)" ] && { echo "already running; use status"; exit 1; }
    mkdir -p "$ROOT"          # before the pidfile: a fresh ROOT has no dir yet
    : > "$PIDFILE"
    echo "[$1] env=$ENVCFG  steps=$STEPS  envs=$ENVS  root=$ROOT"
    for a in $ARMS; do
      ex=$extra
      case " $RESUME_ARMS " in *" $a "*) ex="--resume";; esac
      launch "$a" "$ex"
    done
    echo "  logs under $ROOT/, archived into results/ by scripts/archive_daemon.sh"
    ;;
  pause)     for p in $(live); do kill -STOP "$p"; done; echo "paused: $(live | tr '\n' ' ')";;
  continue)  for p in $(live); do kill -CONT "$p"; done; echo "continued: $(live | tr '\n' ' ')";;
  stop)
    # TERM alone is NOT enough if the arms are paused: a SIGSTOPped process
    # leaves the signal pending and keeps holding its RAM. CONT after TERM so
    # a paused ladder can be stopped without being unpaused by hand first.
    for p in $(live); do kill -TERM "$p" 2>/dev/null; kill -CONT "$p" 2>/dev/null; done
    for _ in $(seq 30); do [ -z "$(live)" ] && break; sleep 1; done
    rem=$(live)
    if [ -n "$rem" ]; then
      echo "still up after 30s, sending KILL: $rem"
      for p in $rem; do kill -KILL "$p" 2>/dev/null; done
      sleep 2
    fi
    echo "stopped; checkpoints are on disk. 'resume' to continue."
    ;;
  status)
    printf '%-11s %-7s %-9s %-11s %s\n' ARM PID STATE STEP "d (last 8 evals)"
    while read -r algo pid; do
      [ -z "${algo:-}" ] && continue
      st=$(kill -0 "$pid" 2>/dev/null && awk '{print $3}' "/proc/$pid/stat" || echo "-")
      case "$st" in R|S|D) st=running;; T) st=PAUSED;; -) st=gone;; *) st=$st;; esac
      m=$(ls -d "$ROOT/$algo"/*/ 2>/dev/null | head -1)
      line=$("$PY" - "$m" <<'PYEOF' 2>/dev/null || echo "- -"
import csv,sys,os
d=sys.argv[1] if len(sys.argv)>1 else ""
p=os.path.join(d,"metrics.csv")
try:
    r=list(csv.DictReader(open(p))); l=r[-8:]
    print(f"{int(float(r[-1]['env_step'])):,}",
          f"{sum(float(x['packages_delivered']) for x in l)/len(l):.2f}")
except Exception: print("- -")
PYEOF
)
      printf '%-11s %-7s %-9s %-11s %s\n' "$algo" "$pid" "$st" ${line}
    done < "$PIDFILE" 2>/dev/null || echo "  no pidfile yet"
    ;;
  *) sed -n '2,12p' "$0"; exit 1;;
esac
