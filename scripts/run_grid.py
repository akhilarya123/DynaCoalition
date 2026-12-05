#!/usr/bin/env python
"""Run a grid of training runs with bounded concurrency.

    python scripts/run_grid.py --env configs/env/transport_fast_shaped.yaml \
        --algos qmix full detached --seeds 0 1 2 3 4 --concurrency 4

Designed for the must-run set in EXPERIMENT_PLAN.md Section 3, where the
paired Full vs Detached comparison needs the **same seeds** for both variants
on the **same machine**.

It is resumable: a run whose ``summary.json`` already exists is skipped, so an
interrupted grid can be restarted with the same command without redoing
finished work or, worse, appending a second run's rows to an existing
``metrics.csv``.

After it finishes, fill in the grouping metrics::

    for d in <run-root>/*/; do python -m dc.eval.evaluator "$d"; done
"""

from __future__ import annotations

import argparse
import itertools
import os
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", required=True)
    p.add_argument("--algos", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--run-root", default="experiments/grid")
    p.add_argument("--total-env-steps", type=int, default=2_000_000)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=50_000)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument(
        "--threads-per-run",
        type=int,
        default=None,
        help="torch intra-op threads per run; default splits the machine's cores evenly. "
             "Without this torch gives EVERY process all cores and they thrash: measured "
             "77 steps/s per run at 4x oversubscription vs 606 steps/s unoversubscribed.",
    )
    p.add_argument("--log-dir", default="/tmp/claude-1000/s/784656142207/scratchpad/grid")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="passed through to train.py; repeatable")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    cores = os.cpu_count() or 4
    threads = args.threads_per_run or max(1, cores // max(1, args.concurrency))
    child_env = {
        **os.environ,
        "OMP_NUM_THREADS": str(threads),
        "MKL_NUM_THREADS": str(threads),
        "TORCH_NUM_THREADS": str(threads),
    }
    print(f"{cores} cores, {args.concurrency} concurrent runs -> {threads} threads each")

    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    python = str(REPO / ".venv/bin/python")

    jobs = []
    for algo, seed in itertools.product(args.algos, args.seeds):
        # run_id is {algo}_n{N}_s{seed}; a finished run leaves summary.json
        done = list(Path(args.run_root).glob(f"{algo}_n*_s{seed}/summary.json"))
        if done:
            print(f"skip  {algo} seed {seed} (already finished)")
            continue
        cmd = [
            python, str(REPO / "scripts/train.py"),
            "--algo", f"configs/algo/{algo}.yaml",
            "--env", args.env,
            "--seed", str(seed),
            "--total-env-steps", str(args.total_env_steps),
            "--num-envs", str(args.num_envs),
            "--eval-every", str(args.eval_every),
            "--run-root", args.run_root,
        ]
        for override in args.set:
            cmd += ["--set", override]
        jobs.append((f"{algo}_s{seed}", cmd))

    print(f"\n{len(jobs)} runs to do, {args.concurrency} at a time "
          f"({args.total_env_steps:,} steps each)\n")
    if args.dry_run:
        for name, cmd in jobs:
            print(" ", name, " ".join(cmd[2:]))
        return

    running: list[tuple[str, subprocess.Popen, float]] = []
    queue = list(jobs)
    started = time.time()

    while queue or running:
        while queue and len(running) < args.concurrency:
            name, cmd = queue.pop(0)
            log = (log_dir / f"{name}.log").open("w")
            proc = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=child_env)
            running.append((name, proc, time.time()))
            print(f"[{time.strftime('%H:%M:%S')}] start {name} ({len(queue)} queued)", flush=True)

        time.sleep(10)
        for entry in list(running):
            name, proc, t0 = entry
            if proc.poll() is None:
                continue
            running.remove(entry)
            mins = (time.time() - t0) / 60
            status = "ok" if proc.returncode == 0 else f"FAILED rc={proc.returncode}"
            print(f"[{time.strftime('%H:%M:%S')}] done  {name} in {mins:.0f}m — {status}", flush=True)

    print(f"\ngrid finished in {(time.time() - started) / 60:.0f} minutes")
    print(f"now run: for d in {args.run_root}/*/; do {python} -m dc.eval.evaluator \"$d\"; done")


if __name__ == "__main__":
    main()
