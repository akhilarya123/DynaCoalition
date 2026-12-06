"""Statistics for the report: scores, IQM + stratified bootstrap, paired differences.

Everything is built on ``metrics.csv`` files (``dc.contracts.METRICS_COLUMNS``),
so it can be developed and tested on synthetic CSVs before any run exists.

Conventions (EXPERIMENT_PLAN.md Sections 4 to 8):

* **Score per run** = mean of the last ``last_k`` evaluations, not just the final one.
* **IQM** = mean of the middle 50% of scores (25% trimmed each side), computed
  directly in numpy. It equals ``rliable.metrics.aggregate_iqm`` (a test checks
  this wherever ``rliable`` imports). We do *not* import ``rliable`` at run time:
  its ``arch`` dependency currently breaks on pandas 3.x.
* **Stratified bootstrap**: each stratum (team size) is resampled on its own,
  with replacement, then the strata are pooled and the statistic recomputed;
  percentile CI. With one stratum this is a plain bootstrap over seeds.
* **Paired differences** (Full minus Detached): pair by ``(n_agents, seed)``. The default
  interval is the paired **t interval** (``scripts/ladder_report.py`` prints the same one, so a
  report never shows two different CIs for one contrast); a percentile bootstrap is available
  as ``method="bootstrap"`` but undercovers at n = 5. Read the interval next to ``wins`` and the
  per-seed dots, and next to ``mde``: with 5 seeds only large effects are detectable.
  ``n_comparisons`` applies a Bonferroni correction when many contrasts are reported.
* Trainer-side machine-dependent numbers (``wall_clock_s``) are only comparable
  between runs from the same machine; filter before calling :func:`overhead_table`.
"""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from dc.contracts import METRICS_COLUMNS, ContractError

__all__ = [
    "load_metrics",
    "final_scores",
    "normalize_scores",
    "iqm",
    "stratified_iqm_ci",
    "iqm_table",
    "paired_seed_diffs",
    "paired_differences",
    "KNOWN_CEILINGS",
    "budget_skew",
    "full_beats_detached",
    "scaling_gap",
    "learning_curve",
    "overhead_table",
    "diagnostics_summary",
    "null_result_table",
    "df_to_markdown",
]

_NUMERIC = [c for c in METRICS_COLUMNS if c not in ("run_id", "algo")]
_RUN_KEY = ["run_id", "algo", "n_agents", "seed"]


# -- loading -----------------------------------------------------------------


def _csv_files(source: str | Path) -> list[Path]:
    p = Path(source)
    if p.is_file():
        return [p]
    if (p / "metrics.csv").is_file():
        return [p / "metrics.csv"]
    files = sorted(p.glob("*/metrics.csv"))
    if not files:
        raise ContractError(f"no metrics.csv found at or under {p}")
    return files


def load_metrics(source: str | Path | Iterable[str | Path]) -> pd.DataFrame:
    """Read metrics into one DataFrame.

    ``source`` may be a csv file, a run directory, a root directory of runs
    (``<root>/<run_id>/metrics.csv``), or a list of any of those. Empty cells
    become NaN. Unknown columns and duplicate ``(run_id, env_step)`` rows raise.
    """
    sources = [source] if isinstance(source, (str, Path)) else list(source)
    frames = []
    for src in sources:
        for f in _csv_files(src):
            df = pd.read_csv(f)
            unknown = set(df.columns) - set(METRICS_COLUMNS)
            if unknown:
                raise ContractError(f"{f} has columns outside the schema: {sorted(unknown)}")
            frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    for col in METRICS_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    for col in _NUMERIC:
        out[col] = pd.to_numeric(out[col], errors="raise")
    out["run_id"] = out["run_id"].astype(str)
    out["algo"] = out["algo"].astype(str)
    if out.duplicated(["run_id", "env_step"]).any():
        raise ContractError("duplicate (run_id, env_step) rows across the given metrics files")
    return out.sort_values(["algo", "n_agents", "seed", "env_step"]).reset_index(drop=True)[
        list(METRICS_COLUMNS)
    ]


# -- scores per run ----------------------------------------------------------


def final_scores(df: pd.DataFrame, metric: str = "return_mean", last_k: int = 5) -> pd.DataFrame:
    """One score per run: the mean of ``metric`` over its last ``last_k`` evaluations.

    Evaluations where ``metric`` is empty are skipped, so a method that cannot
    report it (e.g. ARI for QMIX) simply has no rows.
    """
    if metric not in df.columns:
        raise ContractError(f"unknown metric column {metric!r}")
    if last_k < 1:
        raise ContractError("last_k must be >= 1")
    rows = []
    for key, g in df.groupby(_RUN_KEY, sort=True):
        vals = g.sort_values("env_step")[metric].dropna()
        if vals.empty:
            continue
        tail = vals.iloc[-last_k:]
        rows.append({**dict(zip(_RUN_KEY, key)), "score": float(tail.mean()), "n_evals": int(len(tail))})
    cols = _RUN_KEY + ["score", "n_evals"]
    out = pd.DataFrame(rows, columns=cols)
    out["n_agents"] = out["n_agents"].astype(int)
    out["seed"] = out["seed"].astype(int)
    return out


def normalize_scores(final: pd.DataFrame) -> pd.DataFrame:
    """Add ``score_norm``: min-max scaled to [0, 1] within each team size.

    Team sizes have different return scales, so pooling raw scores would let
    N=24 dominate. The range is taken over every run present at that size, so
    it shifts as more methods are added; use it for the pooled panel only.
    """
    out = final.copy()
    lo = out.groupby("n_agents")["score"].transform("min")
    hi = out.groupby("n_agents")["score"].transform("max")
    span = (hi - lo).to_numpy(float)
    out["score_norm"] = np.divide(
        (out["score"] - lo).to_numpy(float), span, out=np.zeros(len(out)), where=span > 0
    )
    return out


# -- IQM and the stratified bootstrap ---------------------------------------------


def _iqm_rows(x: np.ndarray) -> np.ndarray:
    """IQM along axis 1 of ``(reps, m)``: mean of the middle 50% after sorting."""
    m = x.shape[1]
    cut = int(0.25 * m)
    return np.sort(x, axis=1)[:, cut : m - cut].mean(axis=1)


def iqm(scores: Sequence[float] | np.ndarray) -> float:
    """Interquartile mean of a flat collection of scores."""
    x = np.asarray(scores, dtype=np.float64).reshape(1, -1)
    if x.size == 0:
        raise ContractError("iqm of an empty collection")
    return float(_iqm_rows(x)[0])


def _rng(seed: int, label: str) -> np.random.Generator:
    """Per-label generator: adding methods never changes another method's CI."""
    return np.random.default_rng([int(seed), zlib.crc32(label.encode())])


def stratified_iqm_ci(
    strata: Sequence[np.ndarray],
    *,
    reps: int = 2000,
    ci: float = 0.95,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    """IQM of the pooled strata and its stratified-bootstrap percentile CI."""
    strata = [np.asarray(s, dtype=np.float64).ravel() for s in strata if len(s)]
    if not strata:
        raise ContractError("no scores to aggregate")
    rng = rng or np.random.default_rng(0)
    estimate = iqm(np.concatenate(strata))
    draws = np.concatenate([s[rng.integers(0, len(s), size=(reps, len(s)))] for s in strata], axis=1)
    stats = _iqm_rows(draws)
    a = 100.0 * (1.0 - ci) / 2.0
    lo, hi = np.percentile(stats, [a, 100.0 - a])
    return estimate, float(lo), float(hi)


def iqm_table(
    final: pd.DataFrame,
    *,
    algos: Sequence[str] | None = None,
    pooled: bool = False,
    reps: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> pd.DataFrame:
    """IQM and 95% CI per method.

    ``pooled=False``: one row per (team size, method); the bootstrap resamples
    seeds. ``pooled=True``: one row per method with ``n_agents = 0`` standing for
    "all sizes"; scores are min-max normalised per size and the bootstrap is
    stratified by team size.
    """
    cols = ["algo", "n_agents", "estimate", "ci_low", "ci_high", "n_runs"]
    rows = []
    names = list(algos) if algos is not None else sorted(final["algo"].unique())
    if not pooled:
        for n, g in final.groupby("n_agents"):
            for algo in names:
                s = g.loc[g["algo"] == algo, "score"].to_numpy(float)
                if s.size:
                    est, lo, hi = stratified_iqm_ci([s], reps=reps, ci=ci, rng=_rng(seed, f"{algo}-{n}"))
                    rows.append([algo, int(n), est, lo, hi, int(s.size)])
    else:
        norm = normalize_scores(final)
        for algo in names:
            g = norm[norm["algo"] == algo]
            strata = [x["score_norm"].to_numpy(float) for _, x in g.groupby("n_agents")]
            if strata:
                est, lo, hi = stratified_iqm_ci(strata, reps=reps, ci=ci, rng=_rng(seed, f"{algo}-pooled"))
                rows.append([algo, 0, est, lo, hi, int(sum(len(s) for s in strata))])
    return pd.DataFrame(rows, columns=cols)


# -- paired differences ------------------------------------------------------------

#: Packages delivered per episode by the scripted dribble policy (``scripts/heuristic_ceiling.py``,
#: config B physics, delivery bonus 25). A reference point, not a hard cap. Team sizes not listed
#: fall back to the absolute ``min_delivered`` threshold in :func:`null_result_table`.
KNOWN_CEILINGS: dict[int, float] = {6: 0.75, 12: 2.88}

_T975 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160,
         2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056,
         2.052, 2.048, 2.045, 2.042]  # t(0.975, df) for df = 1..30


def _t_ppf(p: float, df: int) -> float:
    """Student-t quantile. scipy when importable; otherwise the 97.5% table (df <= 30) only."""
    try:
        from scipy import stats

        return float(stats.t.ppf(p, df))
    except ImportError:
        if abs(p - 0.975) < 1e-12 and 1 <= df <= 30:
            return _T975[df - 1]
        raise ContractError("scipy is needed for t quantiles other than 97.5% with df <= 30") from None


def paired_seed_diffs(final: pd.DataFrame, a: str = "full", b: str = "detached") -> pd.DataFrame:
    """Per-seed score differences ``a - b``, paired on ``(n_agents, seed)``."""
    left = final.loc[final["algo"] == a, ["n_agents", "seed", "score"]].rename(columns={"score": "a"})
    right = final.loc[final["algo"] == b, ["n_agents", "seed", "score"]].rename(columns={"score": "b"})
    m = left.merge(right, on=["n_agents", "seed"], how="inner")
    m["diff"] = m["a"] - m["b"]
    return m.sort_values(["n_agents", "seed"]).reset_index(drop=True)


def paired_differences(
    final: pd.DataFrame,
    a: str = "full",
    b: str = "detached",
    *,
    method: str = "t",
    reps: int = 10_000,
    seed: int = 0,
    ci: float = 0.95,
    n_comparisons: int = 1,
    power: float = 0.8,
) -> pd.DataFrame:
    """Mean paired difference ``a - b`` per team size with a CI over seeds.

    ``method="t"`` (default): paired t interval, ``mean +- t * sd / sqrt(n)``. ``"bootstrap"``:
    percentile bootstrap over seeds. ``n_comparisons`` > 1 divides the error rate by that many
    (Bonferroni) for use when many contrasts are read from the same data.

    Columns: ``se`` is the standard error of the mean difference and ``mde`` the minimum
    detectable effect at ``power`` (two-sided, at the interval's level): effects smaller than
    ``mde`` are not reliably detectable with this many seeds, so a CI that includes 0 does not
    show there is no effect. ``mde`` is NaN without scipy.
    """
    if method not in ("t", "bootstrap"):
        raise ContractError(f"method must be 't' or 'bootstrap', got {method!r}")
    if n_comparisons < 1:
        raise ContractError("n_comparisons must be >= 1")
    cols = ["n_agents", "n_pairs", "mean_diff", "ci_low", "ci_high", "wins", "excludes_zero", "se", "mde"]
    alpha = (1.0 - ci) / n_comparisons
    rows = []
    for n, g in paired_seed_diffs(final, a, b).groupby("n_agents"):
        d = g["diff"].to_numpy(float)
        k = len(d)
        se = float(d.std(ddof=1) / np.sqrt(k)) if k >= 2 else float("nan")
        mde = float("nan")
        if k < 2:
            lo = hi = float("nan")
        elif method == "t":
            crit = _t_ppf(1.0 - alpha / 2.0, k - 1)
            lo, hi = float(d.mean() - crit * se), float(d.mean() + crit * se)
        else:
            rng = _rng(seed, f"paired-{a}-{b}-{n}")
            means = d[rng.integers(0, k, size=(reps, k))].mean(axis=1)
            lo, hi = (float(v) for v in np.percentile(means, [100 * alpha / 2.0, 100 * (1 - alpha / 2.0)]))
        if k >= 2:
            try:
                mde = float((_t_ppf(1.0 - alpha / 2.0, k - 1) + _t_ppf(power, k - 1)) * se)
            except ImportError:
                pass
        rows.append([int(n), int(k), float(d.mean()), lo, hi, int((d > 0).sum()),
                     bool(lo > 0 or hi < 0), se, mde])
    return pd.DataFrame(rows, columns=cols)


def full_beats_detached(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Primary success criterion 1: the paired CI is entirely above 0 on at least one team size.

    ``tables`` maps a metric name (``return_mean``, ``packages_delivered``) to the
    output of :func:`paired_differences`. Returns one row per (metric, team size)
    with ``met``; ``met.any()`` is the criterion.
    """
    rows = []
    for metric, t in tables.items():
        for _, r in t.iterrows():
            rows.append({"metric": metric, "n_agents": int(r["n_agents"]),
                         "mean_diff": r["mean_diff"], "ci_low": r["ci_low"],
                         "met": bool(r["ci_low"] > 0)})
    return pd.DataFrame(rows, columns=["metric", "n_agents", "mean_diff", "ci_low", "met"])


def scaling_gap(
    final: pd.DataFrame,
    a: str = "full",
    b: str = "qmix",
    *,
    reps: int = 2000,
    seed: int = 0,
    ci: float = 0.95,
) -> pd.DataFrame:
    """IQM(a) - IQM(b) per team size, resampling both methods' seeds independently."""
    rows = []
    for n, g in final.groupby("n_agents"):
        sa = g.loc[g["algo"] == a, "score"].to_numpy(float)
        sb = g.loc[g["algo"] == b, "score"].to_numpy(float)
        if sa.size == 0 or sb.size == 0:
            continue
        rng = _rng(seed, f"gap-{a}-{b}-{n}")
        da = _iqm_rows(sa[rng.integers(0, len(sa), size=(reps, len(sa)))])
        db = _iqm_rows(sb[rng.integers(0, len(sb), size=(reps, len(sb)))])
        q = 100.0 * (1.0 - ci) / 2.0
        lo, hi = np.percentile(da - db, [q, 100.0 - q])
        rows.append([int(n), iqm(sa) - iqm(sb), float(lo), float(hi), int(len(sa)), int(len(sb))])
    return pd.DataFrame(rows, columns=["n_agents", "gap", "ci_low", "ci_high", "n_a", "n_b"])


# -- curves ------------------------------------------------------------------------


def _masked_mean(a: np.ndarray, axis: int) -> np.ndarray:
    """Mean ignoring NaN; NaN where nothing is valid (no RuntimeWarning)."""
    valid = ~np.isnan(a)
    count = valid.sum(axis=axis)
    total = np.where(valid, a, 0.0).sum(axis=axis)
    return np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)


def learning_curve(
    df: pd.DataFrame,
    metric: str,
    algo: str,
    n_agents: int,
    *,
    reps: int = 1000,
    seed: int = 0,
    ci: float = 0.95,
) -> pd.DataFrame:
    """Mean over seeds at every evaluation step, with a percentile bootstrap CI over seeds."""
    g = df[(df["algo"] == algo) & (df["n_agents"] == n_agents)]
    wide = g.pivot_table(index="seed", columns="env_step", values=metric, aggfunc="mean", dropna=False)
    if wide.empty:
        return pd.DataFrame(columns=["env_step", "mean", "ci_low", "ci_high", "n_seeds"])
    mat = wide.to_numpy(float)  # (seeds, steps)
    n_seeds = (~np.isnan(mat)).sum(axis=0)
    mean = _masked_mean(mat, 0)
    rng = _rng(seed, f"curve-{algo}-{n_agents}-{metric}")
    idx = rng.integers(0, mat.shape[0], size=(reps, mat.shape[0]))
    boot = _masked_mean(mat[idx], 1)  # (reps, steps)
    q = 100.0 * (1.0 - ci) / 2.0
    lo = np.full(mat.shape[1], np.nan)
    hi = np.full(mat.shape[1], np.nan)
    ok = ~np.isnan(boot).any(axis=0)
    if ok.any():
        lo[ok], hi[ok] = np.percentile(boot[:, ok], [q, 100.0 - q], axis=0)
    lo = np.where(n_seeds >= 2, lo, mean)
    hi = np.where(n_seeds >= 2, hi, mean)
    return pd.DataFrame({"env_step": wide.columns.to_numpy(), "mean": mean, "ci_low": lo,
                         "ci_high": hi, "n_seeds": n_seeds})


# -- overhead ----------------------------------------------------------------------


def overhead_table(df: pd.DataFrame, baseline: str = "qmix") -> pd.DataFrame:
    """Seconds per environment step per method, relative to ``baseline``.

    Per run: ``wall_clock_s / env_step`` at its last evaluation that has a wall
    clock; per (method, team size): the median over seeds. **Only meaningful
    among runs measured on the same machine.**
    """
    rows = []
    for key, g in df.groupby(_RUN_KEY):
        g = g.dropna(subset=["wall_clock_s"]).sort_values("env_step")
        if g.empty or g["env_step"].iloc[-1] <= 0:
            continue
        rows.append({**dict(zip(_RUN_KEY, key)),
                     "sec_per_step": float(g["wall_clock_s"].iloc[-1] / g["env_step"].iloc[-1])})
    per_run = pd.DataFrame(rows, columns=_RUN_KEY + ["sec_per_step"])
    if per_run.empty:
        return pd.DataFrame(columns=["algo", "n_agents", "sec_per_step", f"x_{baseline}", "n_runs"])
    agg = (per_run.groupby(["algo", "n_agents"])["sec_per_step"].agg(["median", "size"])
           .rename(columns={"median": "sec_per_step", "size": "n_runs"}).reset_index())
    base = agg[agg["algo"] == baseline].set_index("n_agents")["sec_per_step"]
    agg[f"x_{baseline}"] = agg["n_agents"].map(base)
    agg[f"x_{baseline}"] = agg["sec_per_step"] / agg[f"x_{baseline}"]
    agg["n_agents"] = agg["n_agents"].astype(int)
    return agg[["algo", "n_agents", "sec_per_step", f"x_{baseline}", "n_runs"]]


# -- diagnostics (EXPERIMENT_PLAN.md Section 8) --------------------------------------


def _at(g: pd.DataFrame, col: str, step: float) -> float:
    """Value of ``col`` at the evaluation nearest to ``step`` among rows where it exists."""
    h = g.dropna(subset=[col])
    if h.empty:
        return float("nan")
    return float(h.iloc[(h["env_step"] - step).abs().argmin()][col])


def diagnostics_summary(
    df: pd.DataFrame,
    algo: str = "full",
    *,
    early_frac: float = 0.5,
    grad_collapse: float = 0.1,
    saturated_membership: float = 0.95,
) -> pd.DataFrame:
    """Per-run saturation check for the full method.

    Flags (HEURISTIC thresholds, parameters here, not from the plan):

    * ``td_grad_collapsed_early``: the TD gradient at the graph network, at
      ``early_frac`` of training, is below ``grad_collapse`` times its peak so far.
    * ``membership_saturated_early``: mean max membership at that point is at
      least ``saturated_membership``.
    * ``saturation_suspected``: both. Matches the Section 8 row "TD gradient
      collapses early and mean max membership goes to 1 early".
    """
    cols = ["run_id", "n_agents", "seed", "grad_peak", "grad_early", "mmm_early", "mmm_final",
            "k_eff_final", "td_grad_collapsed_early", "membership_saturated_early",
            "saturation_suspected", "has_diagnostics"]
    rows = []
    for key, g in df[df["algo"] == algo].groupby(_RUN_KEY):
        g = g.sort_values("env_step")
        t_early = early_frac * float(g["env_step"].max())
        upto = g[g["env_step"] <= t_early]
        peak = float(upto["grad_gnn_td"].max()) if upto["grad_gnn_td"].notna().any() else float("nan")
        grad_early = _at(g, "grad_gnn_td", t_early)
        mmm_early = _at(g, "mean_max_membership", t_early)
        has = not (np.isnan(peak) or np.isnan(mmm_early))
        collapsed = bool(has and peak > 0 and grad_early < grad_collapse * peak)
        saturated = bool(has and mmm_early >= saturated_membership)
        rows.append({
            "run_id": key[0], "n_agents": int(key[2]), "seed": int(key[3]),
            "grad_peak": peak, "grad_early": grad_early, "mmm_early": mmm_early,
            "mmm_final": _at(g, "mean_max_membership", float(g["env_step"].max())),
            "k_eff_final": _at(g, "k_eff", float(g["env_step"].max())),
            "td_grad_collapsed_early": collapsed, "membership_saturated_early": saturated,
            "saturation_suspected": collapsed and saturated, "has_diagnostics": has,
        })
    return pd.DataFrame(rows, columns=cols)


def budget_skew(df: pd.DataFrame, algos: "list[str]", n_agents: int, tol: float = 0.05) -> float:
    """Largest relative gap in final ``env_step`` across ``algos`` at one team size.

    A paired contrast between arms trained for different budgets measures the
    BUDGET, not the method. This happened for real: resuming only ``full`` and
    ``poscluster`` to 3M made ``full - qmix`` look significant purely because
    ``full`` had 50% more training (decisions/abhishek.md Section 3.16).
    """
    last = []
    for a in algos:
        g = df[(df["algo"] == a) & (df["n_agents"] == n_agents)]
        if len(g):
            last.append(float(g.groupby(_RUN_KEY)["env_step"].max().mean()))
    if len(last) < 2:
        return 0.0
    return (max(last) - min(last)) / max(last)


def _ceiling_for(n: int, ceiling: "float | dict[int, float] | None") -> "float | None":
    if ceiling is None:
        return None
    if isinstance(ceiling, dict):
        return ceiling.get(int(n))
    return float(ceiling)


def null_result_table(
    df: pd.DataFrame,
    *,
    last_k: int = 5,
    min_delivered: float = 0.5,
    ceiling: "float | dict[int, float] | None" = None,
    min_delivered_frac: float = 0.25,
    budget_tol: float = 0.05,
    reps: int = 10_000,
    seed: int = 0,
    method: str = "t",
    metric: str = "return_mean",
) -> pd.DataFrame:
    """Suggested reading of Full vs Detached per team size (Section 8 of the plan).

    A SUGGESTION for a human to check, built only from ``metrics.csv``. It cannot
    see the Section 8 row "groupings nearly identical (ARI between Full's and
    Detached's groupings ~ 1)", which needs the dumped evaluation records, so that
    case is reported as "diagnostics healthy, check grouping similarity".

    "Learns" thresholds. ``min_delivered`` is an ABSOLUTE package count, valid only at the team
    size it was tuned for (0.5 suits N=12/M=4, scripted ceiling 2.88). At N=6 the ceiling is 0.75,
    so a QMIX at 0.225, 30% of a competent scripted policy and significantly above VDN, was
    reported as "does not learn". Pass ``ceiling`` (one float, or ``{team size: ceiling}``, see
    ``KNOWN_CEILINGS``) for the scale-free test ``min_delivered_frac * ceiling``. The SAME
    threshold is used for the QMIX check and the Full check; team sizes without a known ceiling
    fall back to ``min_delivered``.

    Budgets. A contrast between arms trained for different numbers of steps measures compute, not
    method (see ``budget_skew``), so the Full-vs-Detached row is refused when those two differ by
    more than ``budget_tol``. QMIX's budget only matters for the "QMIX learns" check, so a QMIX
    that fails with a different budget is reported as inconclusive rather than as an environment problem.

    ``metric`` is what the Full-vs-Detached contrast is computed on (``"return_mean"`` or
    ``"packages_delivered"``). When it is ``"packages_delivered"`` and a ceiling is known, the
    healthy-null reading also states how wide the interval is relative to that ceiling (the two
    are in the same units), because a CI that includes 0 and is half the ceiling wide cannot rule
    out a large effect. With ``"return_mean"`` that comparison would mix units and is left empty.
    """
    cols = ["n_agents", "mean_diff", "ci_low", "ci_high", "qmix_delivered", "full_delivered",
            "saturation_runs", "reading", "ceiling", "ci_halfwidth_vs_ceiling"]
    contrast = final_scores(df, metric, last_k)
    pk = final_scores(df, "packages_delivered", last_k)
    paired = paired_differences(contrast, "full", "detached", reps=reps, seed=seed, method=method)
    diag = diagnostics_summary(df, "full")
    rows = []
    for _, r in paired.iterrows():
        n = int(r["n_agents"])
        qm = pk[(pk["algo"] == "qmix") & (pk["n_agents"] == n)]["score"]
        fu = pk[(pk["algo"] == "full") & (pk["n_agents"] == n)]["score"]
        qmix_d = float(qm.mean()) if len(qm) else float("nan")
        full_d = float(fu.mean()) if len(fu) else float("nan")
        d = diag[diag["n_agents"] == n]
        sat_frac = float(d["saturation_suspected"].sum()) / len(d) if len(d) else 0.0
        c = _ceiling_for(n, ceiling)
        thresh = min_delivered_frac * c if c is not None else min_delivered
        pair_skew = budget_skew(df, ["full", "detached"], n, budget_tol)
        qmix_skew = budget_skew(df, ["full", "qmix"], n, budget_tol)
        half = (r["ci_high"] - r["ci_low"]) / 2.0
        rel = half / c if (c is not None and metric == "packages_delivered" and np.isfinite(half)) else float("nan")
        if pair_skew > budget_tol:
            reading = (f"UNEQUAL BUDGETS ({pair_skew:.0%} spread in final env_step between full and detached): "
                       "this row compares arms with different amounts of training. Re-run the arms to a "
                       "common step count before reading the CI.")
        elif np.isnan(qmix_d) or qmix_d < thresh:
            reading = ("Inconclusive: QMIX is below the learning threshold but was trained for a different "
                       "budget than full. Compare at a common step count." if qmix_skew > budget_tol
                       else "Environment problem: QMIX does not learn. Tune physics, shaping or curriculum.")
        elif full_d < thresh:
            reading = "QMIX learns but Full does not: suspect a method/implementation bug. Run the unit tests and check gradients."
        elif r["ci_low"] > 0:
            reading = "Full beats Detached (primary criterion met on this team size)."
        elif sat_frac >= 0.5:
            reading = "Training failure suspected: saturation. Raise T, lower beta_sharp, sharpen later, rerun."
        else:
            reading = "No detectable difference with healthy diagnostics: a reportable null. Check Full/Detached grouping similarity before concluding."
            if np.isfinite(rel) and rel > 0.25:
                reading += (f" UNDERPOWERED: the CI half-width is {rel:.0%} of the scripted ceiling, so effects "
                            "of that size cannot be ruled out.")
        rows.append([n, r["mean_diff"], r["ci_low"], r["ci_high"], qmix_d, full_d,
                     int(d["saturation_suspected"].sum()) if len(d) else 0, reading,
                     c if c is not None else float("nan"), rel])
    return pd.DataFrame(rows, columns=cols)


# -- tiny markdown writer (pandas.to_markdown needs the optional tabulate) -----------


def df_to_markdown(df: pd.DataFrame, floatfmt: str = ".3g") -> str:
    def cell(v) -> str:
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else format(float(v), floatfmt)
        return str(v)

    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])
