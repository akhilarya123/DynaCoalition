#!/usr/bin/env python
"""The N=6 ablation ladder, as one table plus the paired contrasts that matter.

    python scripts/ladder_report.py                      # at whatever step runs reached
    python scripts/ladder_report.py --at 2000000         # frozen at the 2M snapshot

Every number in decisions/abhishek.md Section 3.14 comes from here. The point of
``--at`` is caveat 2: nothing had converged at 2M, so the ladder may have been
ranking learning SPEED rather than asymptote. Running the same report at 2M and
again at 4M answers that directly -- if the ordering survives it is a real
difference, and if it collapses the 2M headline was a speed artefact.

Scores are the mean of the last 5 evaluations at or before ``--at``. Contrasts
are paired on seed (same seed, same machine) with a 95% t interval, which is the
only honest test at n=5.
"""
from __future__ import annotations

import argparse
import collections
import csv
import glob
import math
import os
import statistics as st

# t_.975 by degrees of freedom, so we do not need scipy for n <= 10
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
SOFT = ("full", "detached", "random_s", "uniform_s")
HARD = ("oracle", "poscluster")
ORDER = ("vdn", "qmix", "oracle", "poscluster", "detached", "full", "uniform_s", "random_s")


def load(run_root: str, at: int | None):
    runs = collections.defaultdict(dict)
    for d in sorted(glob.glob(os.path.join(run_root, "*_n*_s*/"))):
        name = os.path.basename(d.rstrip("/"))
        algo, seed = name.rsplit("_n", 1)[0], int(name.rsplit("_s", 1)[1])
        f = os.path.join(d, "metrics.csv")
        if not os.path.exists(f):
            continue
        rows = [r for r in csv.DictReader(open(f)) if r.get("packages_delivered")]
        if at is not None:
            rows = [r for r in rows if int(float(r["env_step"])) <= at]
        if rows:
            runs[algo][seed] = rows
    return runs


def score(rows, col="packages_delivered"):
    v = [float(r[col]) for r in rows if r.get(col)]
    return st.mean(v[-5:]) if v else float("nan")


def last_step(runs, a):
    return max(int(float(runs[a][k][-1]["env_step"])) for k in runs[a])


def paired(runs, a, b, col="packages_delivered"):
    ks = sorted(set(runs.get(a, {})) & set(runs.get(b, {})))
    if len(ks) < 2:
        return None
    d = [score(runs[a][k], col) - score(runs[b][k], col) for k in ks]
    m, se = st.mean(d), st.stdev(d) / math.sqrt(len(d))
    t = T95.get(len(d) - 1, 1.96)
    return m, m - t * se, m + t * se, sum(1 for x in d if x > 0), len(d)


def show(label, r):
    if r is None:
        print(f"  {label:<28} (not enough paired seeds)")
        return
    m, lo, hi, w, n = r
    sig = "  SIGNIFICANT" if (lo > 0 or hi < 0) else ""
    print(f"  {label:<28} {m:+.3f}  [{lo:+.3f}, {hi:+.3f}]  wins {w}/{n}{sig}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-root", default="experiments/grid")
    p.add_argument("--at", type=int, default=None, help="truncate every run to this env_step")
    p.add_argument("--ceiling", type=float, default=0.75,
                   help="scripted dribble heuristic; a reference point, NOT a hard cap")
    args = p.parse_args()

    runs = load(args.run_root, args.at)
    if not runs:
        raise SystemExit(f"no runs under {args.run_root}")

    print(f"{args.run_root}" + (f", truncated at {args.at:,} env steps" if args.at else ""))
    print(f"score = mean of last 5 evals; ceiling {args.ceiling} = scripted dribble heuristic\n")
    print(f"{'method':<12}{'seeds':>6}{'steps':>11}{'packages':>10}{'%ceil':>7}"
          f"{'max_memb':>9}{'k_eff':>7}   per seed")
    for a in ORDER:
        if a not in runs:
            continue
        seeds = sorted(runs[a])
        v = [score(runs[a][k]) for k in seeds]
        steps = max(int(float(runs[a][k][-1]["env_step"])) for k in seeds)
        mm = [score(runs[a][k], "mean_max_membership") for k in seeds]
        ke = [score(runs[a][k], "k_eff") for k in seeds]
        mm = [x for x in mm if not math.isnan(x)]
        ke = [x for x in ke if not math.isnan(x)]
        m = st.mean(v)
        print(f"{a:<12}{len(v):>6}{steps:>11,}{m:>10.3f}{100 * m / args.ceiling:>6.0f}%"
              f"{(st.mean(mm) if mm else float('nan')):>9.3f}{(st.mean(ke) if ke else float('nan')):>7.2f}"
              f"   " + ", ".join(f"{x:.2f}" for x in v))

    print("\npaired contrasts on packages, 95% CI")
    print("  (a contrast is SKIPPED when its two arms trained for different budgets --")
    print("   comparing a 3M arm against a 2M one measures the budget, not the method)")
    for a, b in (("full", "detached"), ("random_s", "full"), ("uniform_s", "random_s"),
                 ("uniform_s", "full"), ("uniform_s", "qmix"),
                 ("full", "poscluster"), ("full", "oracle"), ("full", "qmix"),
                 ("random_s", "qmix"), ("qmix", "vdn")):
        if a not in runs or b not in runs:
            continue
        sa, sb = last_step(runs, a), last_step(runs, b)
        if abs(sa - sb) > 0.05 * max(sa, sb):
            print(f"  {a + ' - ' + b:<28} SKIPPED: {a} ran to {sa:,}, {b} to {sb:,}")
            continue
        show(f"{a} - {b}", paired(runs, a, b))

    soft = [a for a in SOFT if a in runs]
    hard = [a for a in HARD if a in runs]
    if soft and hard:
        steps = {a: last_step(runs, a) for a in soft + hard}
        if max(steps.values()) - min(steps.values()) > 0.05 * max(steps.values()):
            print("\n  soft-vs-hard SKIPPED: unequal budgets " +
                  ", ".join(f"{a}={v:,}" for a, v in steps.items()))
            return
        ks = sorted(set.intersection(*[set(runs[a]) for a in soft + hard]))
        if len(ks) >= 2:
            d = [st.mean([score(runs[a][k]) for a in soft])
                 - st.mean([score(runs[a][k]) for a in hard]) for k in ks]
            m, se = st.mean(d), st.stdev(d) / math.sqrt(len(d))
            t = T95.get(len(d) - 1, 1.96)
            print(f"\n  soft {soft} vs hard {hard}")
            show("soft - hard", (m, m - t * se, m + t * se, sum(1 for x in d if x > 0), len(d)))


if __name__ == "__main__":
    main()
