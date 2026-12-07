#!/usr/bin/env bash
# Snapshot a finished (or in-flight) run's LIGHT results into results/, which is
# tracked by git.  Heavy artefacts (checkpoints/, eval/, *.pt) stay in
# experiments/ and are gitignored.
#
# WHY THIS EXISTS.  The v2 4M runs were lost in the 2026-12-06 reboot because
# their run-roots were under /tmp.  Rule 3.32 moved run-roots onto /home, which
# makes them reboot-proof -- but only git makes them loss-proof.  metrics.csv +
# summary.json + config.yaml are ~20 KB per run and are the entire scientific
# record: every number in decisions/abhishek.md can be rebuilt from them.
# Checkpoints are 58 MB and are only needed to resume or to render a GIF.
#
#   usage:  scripts/archive_run.sh experiments/v4_2x2/b25_mass [...]
#           scripts/archive_run.sh --all
set -eu
cd "$(dirname "$0")/.."
REPO=$PWD

archive_one () {
  local src=$1
  local rel=${src#experiments/}
  for leaf in "$src"/*/; do
    [ -d "$leaf" ] || continue
    local dst="results/${rel}/$(basename "$leaf")"
    mkdir -p "$dst"
    for f in metrics.csv summary.json config.yaml; do
      [ -f "$leaf/$f" ] && cp -p "$leaf/$f" "$dst/$f"
    done
    local n steps status
    n=$(( $(wc -l < "$dst/metrics.csv" 2>/dev/null || echo 1) - 1 ))
    steps=$(tail -1 "$dst/metrics.csv" 2>/dev/null | cut -d, -f5)
    status=$([ -f "$leaf/summary.json" ] && echo DONE || echo RUNNING)
    printf '%-46s %-8s %7s rows  last step %s\n' "$dst" "$status" "$n" "${steps:-?}"
  done
  # a copy of the launch log, if the runner wrote one next to the run-root
  [ -f "$src.log" ] && cp -p "$src.log" "results/${rel}.log" || true
}

if [ "${1:-}" = "--all" ]; then
  for d in experiments/*/*/; do
    d=${d%/}
    # a run-root is a dir whose children hold metrics.csv
    compgen -G "$d/*/metrics.csv" >/dev/null 2>&1 && archive_one "$d" || true
  done
else
  for d in "$@"; do archive_one "${d%/}"; done
fi
