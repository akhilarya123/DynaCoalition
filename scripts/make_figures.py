#!/usr/bin/env python
"""Render every report figure and table.

    python scripts/make_figures.py --results experiments --out figures/results
    python scripts/make_figures.py --synthetic --out figures/synthetic
    python scripts/make_figures.py --synthetic --scenario saturation --out /tmp/sat

``--results`` takes a metrics.csv, a run directory, or a root of runs
(``<root>/<run_id>/metrics.csv``). Figures built from ``--synthetic`` data are
stamped SYNTHETIC; they are invented curves, never results.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from dc.analysis.aggregate import load_metrics
from dc.analysis.plots import make_all
from dc.analysis.synthetic import SCENARIOS, make_synthetic_metrics


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--results", type=Path, nargs="+", help="metrics.csv / run dir / root of runs")
    src.add_argument("--synthetic", action="store_true", help="use invented data (watermarked)")
    ap.add_argument("--scenario", choices=SCENARIOS, default="full_wins", help="synthetic scenario")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--last-k", type=int, default=5, help="evaluations averaged into a run's score")
    ap.add_argument("--reps", type=int, default=2000, help="bootstrap resamples")
    ap.add_argument("--fmt", default="png", choices=["png", "pdf", "svg"])
    args = ap.parse_args(argv)

    if args.synthetic:
        df, mark = make_synthetic_metrics(scenario=args.scenario), "SYNTHETIC"
    else:
        df, mark = load_metrics(args.results), None
    res = make_all(df, args.out, last_k=args.last_k, reps=args.reps, fmt=args.fmt, watermark=mark)

    print(f"{df['run_id'].nunique()} runs, {len(df)} evaluation rows -> {args.out}")
    for name, path in res["figures"].items():
        print(f"  figure  {name:26s} {path}")
    for name, paths in res["tables"].items():
        print(f"  table   {name:26s} {paths[0].name}, {paths[1].name}")
    for name, why in res["skipped"].items():
        print(f"  SKIPPED {name:26s} {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
