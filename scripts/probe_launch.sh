#!/usr/bin/env bash
# 3.38 follow-up: did obs_all_packages break learning, or the attributes?
#
# The first enriched ladder turned on four channels at once and learning slowed
# 4-7x. Two of those changes pull in opposite directions: the crew/mass
# attributes ADD the information 3.38 showed was missing, while obs_all_packages
# REMOVES the distance-sorted "your 2 nearest packages" bias the agent had been
# relying on. Attributes do not need stable identity -- "the package nearest me
# needs 3 robots" rides fine on a distance-sorted block -- so these probes keep
# the sorting and add the attributes.
#
#   A  attributes only                 obs_dim 22  (baseline is 16)
#   B  attributes + other agents       obs_dim 42
#
# Read against the known baseline qmix curve at ~1.0M: old-obs was at +41 return
# by 870k and +78 by 1.18M; the enriched run was at +1. If a probe is tracking
# the baseline it works, and no extra steps will rescue one that is not.
set -u
cd "$(dirname "$0")/.."
PY=$PWD/.venv/bin/python
ROOT=experiments/obs_probe
PIDFILE=$ROOT/.pids
mkdir -p "$ROOT"; : > "$PIDFILE"

launch () {   # name cfg threads extra...
  local name=$1 cfg=$2 thr=$3; shift 3
  OMP_NUM_THREADS=$thr MKL_NUM_THREADS=$thr TORCH_NUM_THREADS=$thr \
  setsid nohup "$PY" scripts/train.py \
      --env "$cfg" --algo configs/algo/qmix.yaml \
      --num-envs 64 --seed 0 "$@" \
      >> "$ROOT/$name.log" 2>&1 < /dev/null &
  echo "$name $!" >> "$PIDFILE"
  printf '  %-12s pid %-8s %s threads -> %s\n' "$name" "$!" "$thr" "$ROOT/$name.log"
}

launch probeA configs/env/_probe_A.yaml 6 --total-env-steps 2000000 --run-root "$ROOT/A"
launch probeB configs/env/_probe_B.yaml 6 --total-env-steps 2000000 --run-root "$ROOT/B"

# finish the enriched qmix to 4M for a clean endpoint (~290k steps left)
OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TORCH_NUM_THREADS=4 \
setsid nohup "$PY" scripts/train.py \
    --env configs/env/transport_coalition_v4_obs.yaml --algo configs/algo/qmix.yaml \
    --total-env-steps 4000000 --num-envs 64 --seed 0 \
    --run-root experiments/obs_v4/qmix --resume \
    >> experiments/obs_v4/qmix.log 2>&1 < /dev/null &
echo "qmix_finish $!" >> "$PIDFILE"
printf '  %-12s pid %-8s 4 threads -> experiments/obs_v4/qmix.log (resume to 4M)\n' "qmix_finish" "$!"
