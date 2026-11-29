"""Synthetic ``metrics.csv`` data, so every figure can be built before any run exists.

NOTHING HERE IS A RESULT. Run ids start with ``synth_`` and the figure code
stamps SYNTHETIC on every plot made from this data. The numbers are invented
curves with plausible shapes; they exist to exercise the analysis code.

Scenarios (what the generator plants, so tests can check the analysis finds it):

* ``full_wins``  Full is clearly better than Detached (the hoped-for result).
* ``null``       Full and Detached share the same level: no effect.
* ``saturation`` As ``null``, but Full's TD gradient collapses and its memberships
                 saturate early (the Section 8 training-failure signature).
* ``env_fails``  Nobody learns (the Section 8 environment-problem signature).

Realism that matters for the statistics: every run at the same (team size, seed)
shares a "seed difficulty" offset across methods, mimicking paired runs on the
same seeds, so paired Full-minus-Detached differences are tighter than unpaired.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from dc.contracts import METRICS_COLUMNS

__all__ = ["ALGOS", "SCENARIOS", "make_synthetic_metrics", "write_synthetic_runs"]

ALGOS = ("qmix", "vdn", "vast_spatial", "poscluster", "random_s", "nearest",
         "detached", "full", "oracle")
SCENARIOS = ("full_wins", "null", "saturation", "env_fails")

# final return as a multiple of the base level (qmix = 1.0)
_LEVEL = {"qmix": 1.00, "vdn": 0.90, "vast_spatial": 1.05, "poscluster": 1.08, "random_s": 0.95,
          "nearest": 1.15, "detached": 1.12, "full": 1.12, "oracle": 1.30}
# ARI(contact) plateau; None = method reports no memberships
_ARI = {"qmix": None, "vdn": None, "vast_spatial": 0.40, "poscluster": 0.55, "random_s": 0.00,
        "nearest": 0.90, "detached": 0.50, "full": 0.50, "oracle": 1.00}
_SWITCH = {"vast_spatial": 0.03, "poscluster": 0.25, "random_s": 0.90, "nearest": 0.08,
           "detached": 0.15, "full": 0.15, "oracle": 0.05}
# seconds per environment step on one imaginary machine
_SPS = {"qmix": 1.0e-3, "vdn": 0.9e-3, "vast_spatial": 1.2e-3, "poscluster": 1.4e-3,
        "random_s": 1.3e-3, "nearest": 1.4e-3, "detached": 1.6e-3, "full": 1.6e-3, "oracle": 1.4e-3}
_BUDGET = {12: 500_000, 24: 750_000}


def _rng(*key: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence(list(key)))


def _run(algo: str, n: int, seed: int, scenario: str, eval_every: int, effect: float) -> pd.DataFrame:
    a_idx = ALGOS.index(algo)
    rng = _rng(a_idx, n, seed, 1)
    steps = np.arange(eval_every, _BUDGET.get(n, 500_000) + 1, eval_every)
    frac = steps / steps[-1]
    base = 40.0 * (n / 12.0)
    difficulty = _rng(n, seed, 999).normal(0.0, 0.06)  # shared by every method at this (n, seed)

    level = _LEVEL[algo]
    if algo == "full" and scenario == "full_wins":
        level = _LEVEL["detached"] + effect
    if scenario == "env_fails":
        level = 0.02  # nobody learns
    tau = {"qmix": 0.35, "vdn": 0.35}.get(algo, 0.30)  # fraction of the budget
    curve = base * level * (1.0 + difficulty) * (1.0 - np.exp(-frac / tau))
    ret = curve + rng.normal(0.0, 0.03 * base, len(steps))
    packages = np.clip(ret, 0.0, None) / 10.0 + np.abs(rng.normal(0.0, 0.05, len(steps)))

    rows = {c: np.full(len(steps), np.nan) for c in METRICS_COLUMNS}
    rows["run_id"] = np.array([f"synth_{algo}_n{n}_s{seed}"] * len(steps), dtype=object)
    rows["algo"] = np.array([algo] * len(steps), dtype=object)
    rows["n_agents"], rows["seed"], rows["env_step"] = n, seed, steps
    rows["wall_clock_s"] = steps * _SPS[algo] * (n / 12.0) * (1.0 + rng.normal(0, 0.02, len(steps)))
    rows["return_mean"] = ret
    rows["return_std"] = np.abs(0.08 * ret) + 0.5
    rows["packages_delivered"] = packages

    plateau = _ARI[algo]
    if plateau is not None:
        grow = 1.0 - np.exp(-frac / 0.25) if algo in ("full", "detached", "poscluster", "vast_spatial") else 1.0
        noise = rng.normal(0.0, 0.02, len(steps))
        rows["ari_contact"] = np.clip(plateau * grow + noise, -0.1, 1.0)
        rows["ari_all"] = np.clip(0.85 * plateau * grow + noise, -0.1, 1.0)
        rows["switch_rate"] = np.clip(_SWITCH[algo] * (1.2 - 0.4 * frac) + rng.normal(0, 0.01, len(steps)), 0, 1)

    if algo in ("full", "detached"):
        k = n // 2
        late = frac > 0.8
        if algo == "full" and scenario == "saturation":
            grad = 0.5 * np.exp(-frac / 0.03) + 1e-5
            mmm = np.clip(0.45 + 3.0 * frac, 0.45, 0.995)
        else:
            grad = 0.5 * np.exp(-frac / 0.6) + 0.02
            mmm = 0.45 + 0.15 * frac + np.where(late, 0.25 * (frac - 0.8) / 0.2, 0.0)
        if algo == "full":
            rows["grad_gnn_td"] = grad * (1.0 + rng.normal(0, 0.05, len(steps)))
        rows["mean_max_membership"] = np.clip(mmm + rng.normal(0, 0.01, len(steps)), 0.0, 1.0)
        rows["k_eff"] = np.clip(k - 2.0 * frac + rng.normal(0, 0.2, len(steps)), 1.0, k)
    return pd.DataFrame(rows)[list(METRICS_COLUMNS)]


def make_synthetic_metrics(
    *,
    algos: tuple[str, ...] = ALGOS,
    team_sizes: tuple[int, ...] = (12, 24),
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    scenario: str = "full_wins",
    eval_every: int = 10_000,
    effect: float = 0.15,
) -> pd.DataFrame:
    """Invented metrics for every (method, team size, seed). Deterministic."""
    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}, got {scenario!r}")
    frames = [_run(a, n, s, scenario, eval_every, effect) for a in algos for n in team_sizes for s in seeds]
    return pd.concat(frames, ignore_index=True)


def write_synthetic_runs(root: str | Path, **kwargs) -> list[Path]:
    """Write ``<root>/<run_id>/metrics.csv`` per run, like real experiments/ does."""
    df = make_synthetic_metrics(**kwargs)
    paths = []
    for run_id, g in df.groupby("run_id"):
        p = Path(root) / str(run_id) / "metrics.csv"
        p.parent.mkdir(parents=True, exist_ok=True)
        g.to_csv(p, index=False)
        paths.append(p)
    return paths
