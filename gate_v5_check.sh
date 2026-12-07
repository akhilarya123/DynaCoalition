#!/usr/bin/env bash
# Replicate 3.33's v4 reference and screen the T=600 cell.
#
# The explicit --masses/--mass-reward/--stiction below are now REDUNDANT: since
# 977570f the gate reads all of them from --env. They are kept deliberately, so
# this script reproduces 3.33's sweep byte-for-byte under either gate version.
# Check the ENFORCED: line in the output -- it reports the physics actually
# simulated, which is what four wrong runs on 2026-12-07 failed to notice.
set -u -o pipefail
cd /home/abhis/dc-env
export PYTHONPATH=/home/abhis/dc-env/src
PY=/home/abhis/DynaCoalition/.venv/bin/python
rungate () {
  OMP_NUM_THREADS=4 "$PY" scripts/coalition_gate.py \
    --env configs/env/transport_coalition_v4.yaml \
    --masses 1.5 3.0 4.5 4.5 --mass-reward --stiction 1 2 3 3 --packages 4 \
    --collision 0.0 --cap 0.06 --episodes 128 "$@" 2>&1 | grep -Ev '^[[:space:]]*$'
}
echo "######## REPLICATION: v4 reference (RESPAWN) T=400 -- 3.33 claims 2.05x"
rungate --steps 400
echo "######## v5 no-respawn T=400 -- 3.33 claims 2.25x / 1.29x"
rungate --no-respawn --steps 400
echo "######## v5 no-respawn T=600 -- the untested cell"
rungate --no-respawn --steps 600
echo ALLDONE
