"""Report figures and tables, built from ``metrics.csv`` data.

Entry point: :func:`make_all`. It renders every figure and table it can from
the data it is given and records why it skipped the rest, so the same call
works on synthetic data now and on half-finished real results later.

Figures use ``matplotlib.figure.Figure`` directly (no pyplot), so there is no
global backend state. Anything made from synthetic data must pass
``watermark="SYNTHETIC"``; it is stamped across every figure.

Figure inventory (EXPERIMENT_PLAN.md Sections 5 to 8):

* learning_return / learning_packages   curves, mean + CI band, per-seed lines faint
* iqm_return / iqm_packages             IQM + 95% stratified bootstrap CI, per size and pooled
* paired_full_vs_detached               per-seed Full - Detached dots, mean, bootstrap CI
* ari_curves, ari_vs_return             grouping quality, and whether it buys return
* switch_rate                           stability of the groupings
* diagnostics                           TD-gradient size, membership sharpness, K_eff
* scaling_gap                           return gap over QMIX versus team size

Tables: iqm_return, paired, success_criteria, overhead, null_result, diagnostics_runs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

from dc.analysis import aggregate as agg

__all__ = [
    "COLORS", "LABELS", "plot_learning_curves", "plot_iqm", "plot_paired", "plot_ari_curves",
    "plot_ari_vs_return", "plot_diagnostics", "plot_scaling_gap", "make_all",
]

COLORS = {
    "qmix": "#7f7f7f", "vdn": "#bcbd22", "vast_spatial": "#8c564b", "poscluster": "#17becf",
    "random_s": "#9467bd", "uniform_s": "#ff7f0e", "nearest": "#e377c2", "detached": "#1f77b4", "full": "#d62728",
    "oracle": "#2ca02c",
}
LABELS = {
    "qmix": "QMIX", "vdn": "VDN", "vast_spatial": "VAST-spatial", "poscluster": "Position clustering",
    "random_s": "Random S", "uniform_s": "Uniform S (constant)", "nearest": "Nearest package", "detached": "Detached ablation",
    "full": "Full DynaCoalition", "oracle": "Oracle (contact)",
}
_MAIN = ("qmix", "detached", "full", "oracle")  # drawn bold; the rest are controls
_METRIC_LABEL = {"return_mean": "Team return", "packages_delivered": "Packages delivered / episode",
                 "ari_contact": "ARI (contact agents)", "ari_all": "ARI (all agents)",
                 "switch_rate": "Switch rate"}


# -- helpers -------------------------------------------------------------------


def _color(a: str) -> str:
    return COLORS.get(a, "#333333")


def _label(a: str) -> str:
    return LABELS.get(a, a)


def _stamp(fig: Figure, watermark: str | None) -> None:
    if watermark:
        fig.text(0.5, 0.5, watermark, rotation=30, fontsize=54, color="#888888", alpha=0.18,
                 ha="center", va="center", zorder=100)


def _kfmt(ax, axis: str = "x") -> None:
    fmt = FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(fmt)


def _present(df: pd.DataFrame, algos: Sequence[str] | None, metric: str) -> list[str]:
    """Methods that have at least one non-empty ``metric``, in the canonical order."""
    have = set(df.loc[df[metric].notna(), "algo"].unique())
    order = list(algos) if algos is not None else list(COLORS) + sorted(have - set(COLORS))
    return [a for a in order if a in have]


def _sizes(df: pd.DataFrame, team_sizes: Sequence[int] | None) -> list[int]:
    return sorted(team_sizes) if team_sizes is not None else sorted(int(n) for n in df["n_agents"].unique())


def _legend(fig: Figure, algos: Sequence[str]) -> None:
    handles = [Line2D([0], [0], color=_color(a), lw=2.4 if a in _MAIN else 1.4,
                      ls="-" if a in _MAIN else "--") for a in algos]
    fig.legend(handles, [_label(a) for a in algos], loc="outside lower center",
               ncol=min(len(algos), 5), frameon=False)


# -- learning curves ---------------------------------------------------------------


def plot_learning_curves(
    df: pd.DataFrame,
    metric: str = "return_mean",
    *,
    algos: Sequence[str] | None = None,
    team_sizes: Sequence[int] | None = None,
    per_seed: bool = True,
    reps: int = 1000,
    watermark: str | None = None,
) -> Figure:
    names, sizes = _present(df, algos, metric), _sizes(df, team_sizes)
    fig = Figure(figsize=(5.4 * len(sizes), 4.6), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(sizes), squeeze=False)[0])
    for ax, n in zip(axes, sizes):
        for a in names:
            g = df[(df["algo"] == a) & (df["n_agents"] == n)]
            if g[metric].notna().sum() == 0:
                continue
            if per_seed:
                for _, s in g.groupby("seed"):
                    s = s.sort_values("env_step")
                    ax.plot(s["env_step"], s[metric], color=_color(a), lw=0.6, alpha=0.12)
            c = agg.learning_curve(df, metric, a, n, reps=reps)
            main = a in _MAIN
            ax.fill_between(c["env_step"], c["ci_low"], c["ci_high"], color=_color(a), alpha=0.15, lw=0)
            ax.plot(c["env_step"], c["mean"], color=_color(a), lw=2.2 if main else 1.3,
                    ls="-" if main else "--")
        ax.set_title(f"N = {n}")
        ax.set_xlabel("environment steps")
        ax.set_ylabel(_METRIC_LABEL.get(metric, metric))
        ax.grid(alpha=0.25)
        _kfmt(ax)
    _legend(fig, names)
    fig.suptitle(f"{_METRIC_LABEL.get(metric, metric)}: mean over seeds, 95% bootstrap band")
    _stamp(fig, watermark)
    return fig


# -- IQM ---------------------------------------------------------------------------


def _dotplot(ax, table: pd.DataFrame, order: Sequence[str]) -> None:
    t = table.set_index("algo").reindex([a for a in order if a in set(table["algo"])])
    t = t.sort_values("estimate")
    y = np.arange(len(t))
    for i, (a, r) in enumerate(t.iterrows()):
        ax.errorbar(r["estimate"], i, xerr=[[r["estimate"] - r["ci_low"]], [r["ci_high"] - r["estimate"]]],
                    fmt="o", color=_color(a), ms=7 if a in _MAIN else 5, capsize=3, lw=1.6)
    ax.set_yticks(y)
    ax.set_yticklabels([_label(a) for a in t.index])
    ax.grid(axis="x", alpha=0.25)


def plot_iqm(
    final: pd.DataFrame,
    *,
    xlabel: str = "IQM of final score",
    pooled: bool = True,
    algos: Sequence[str] | None = None,
    reps: int = 2000,
    watermark: str | None = None,
) -> Figure:
    """IQM with 95% stratified-bootstrap CIs: one panel per team size, plus a pooled panel."""
    sizes = sorted(int(n) for n in final["n_agents"].unique())
    order = list(algos) if algos is not None else list(COLORS) + sorted(set(final["algo"]) - set(COLORS))
    ncols = len(sizes) + (1 if pooled and len(sizes) > 1 else 0)
    fig = Figure(figsize=(5.0 * ncols, 4.4), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, ncols, squeeze=False)[0])
    per_n = agg.iqm_table(final, algos=algos, reps=reps)
    for ax, n in zip(axes, sizes):
        _dotplot(ax, per_n[per_n["n_agents"] == n], order)
        ax.set_title(f"N = {n}")
        ax.set_xlabel(xlabel)
    if ncols > len(sizes):
        _dotplot(axes[-1], agg.iqm_table(final, algos=algos, pooled=True, reps=reps), order)
        axes[-1].set_title("All sizes (min-max normalised,\nstratified by team size)")
        axes[-1].set_xlabel("normalised " + xlabel)
    fig.suptitle("Interquartile mean, 95% stratified bootstrap CI")
    _stamp(fig, watermark)
    return fig


# -- paired Full - Detached ----------------------------------------------------------


def plot_paired(
    finals: dict[str, pd.DataFrame],
    a: str = "full",
    b: str = "detached",
    *,
    reps: int = 10_000,
    method: str = "t",
    watermark: str | None = None,
) -> Figure:
    """Per-seed paired differences ``a - b`` per metric and team size (primary criterion 1)."""
    metrics = list(finals)
    fig = Figure(figsize=(5.6 * len(metrics), 3.4), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(metrics), squeeze=False)[0])
    rng = np.random.default_rng(0)
    for ax, m in zip(axes, metrics):
        seeds = agg.paired_seed_diffs(finals[m], a, b)
        summ = agg.paired_differences(finals[m], a, b, reps=reps, method=method)
        for i, r in enumerate(summ.itertuples(index=False)):
            d = seeds.loc[seeds["n_agents"] == r.n_agents, "diff"].to_numpy(float)
            ax.scatter(d, i + rng.uniform(-0.12, 0.12, len(d)), s=22, color="#555555", alpha=0.7, zorder=3)
            col = "#d62728" if r.ci_low > 0 else "#1f77b4"
            ax.errorbar(r.mean_diff, i, xerr=[[r.mean_diff - r.ci_low], [r.ci_high - r.mean_diff]],
                        fmt="D", color=col, capsize=4, lw=2, ms=7, zorder=4)
        ax.axvline(0, color="black", lw=1)
        ax.set_yticks(range(len(summ)))
        ax.set_yticklabels([f"N = {r.n_agents}\n{r.wins}/{r.n_pairs} seeds > 0" for r in summ.itertuples()])
        ax.set_ylim(-0.6, len(summ) - 0.4)
        ax.set_xlabel(f"{_label(a)} - {_label(b)}: {_METRIC_LABEL.get(m, m)}")
        ax.grid(axis="x", alpha=0.25)
    fig.suptitle(f"Paired difference per seed (dots), mean and 95% {'t' if method == 't' else 'bootstrap'} CI (diamond)")
    _stamp(fig, watermark)
    return fig


# -- grouping quality ----------------------------------------------------------------


def plot_ari_curves(df: pd.DataFrame, *, metric: str = "ari_contact", algos: Sequence[str] | None = None,
                    team_sizes: Sequence[int] | None = None, watermark: str | None = None) -> Figure:
    fig = plot_learning_curves(df, metric, algos=algos, team_sizes=team_sizes, per_seed=False,
                               watermark=watermark)
    for ax in fig.axes:
        ax.set_ylim(-0.15, 1.05)
        ax.axhline(0.5, color="black", lw=0.8, ls=":")  # success criterion: ARI >= 0.5
    fig.suptitle(f"{_METRIC_LABEL.get(metric, metric)} against ground-truth packages (dotted: 0.5 target)")
    return fig


def plot_ari_vs_return(final_ari: pd.DataFrame, final_ret: pd.DataFrame, *,
                       watermark: str | None = None) -> Figure:
    """Run-level scatter: does better grouping translate into better return?"""
    key = ["run_id", "algo", "n_agents", "seed"]
    norm = agg.normalize_scores(final_ret)[key + ["score_norm"]]
    m = final_ari[key + ["score"]].rename(columns={"score": "ari"}).merge(norm, on=key)
    fig = Figure(figsize=(6.4, 4.8), layout="constrained")
    ax = fig.subplots()
    marks = {n: mk for n, mk in zip(sorted(m["n_agents"].unique()), "os^Dv")}
    for (a, n), g in m.groupby(["algo", "n_agents"]):
        ax.scatter(g["ari"], g["score_norm"], color=_color(a), marker=marks[n], s=36, alpha=0.8,
                   edgecolor="white", lw=0.5)
    rho = _spearman(m["ari"].to_numpy(float), m["score_norm"].to_numpy(float))
    ax.set_xlabel("final ARI (contact agents)")
    ax.set_ylabel("final return (min-max normalised per team size)")
    ax.set_title(f"Grouping quality vs return\nSpearman rho = {rho:.2f} over {len(m)} runs")
    ax.grid(alpha=0.25)
    algos = [a for a in COLORS if a in set(m["algo"])]
    handles = [Line2D([0], [0], marker="o", ls="", color=_color(a)) for a in algos]
    handles += [Line2D([0], [0], marker=mk, ls="", color="#444444") for mk in marks.values()]
    fig.legend(handles, [_label(a) for a in algos] + [f"N = {n}" for n in marks],
               loc="outside right upper", frameon=False, fontsize=8)
    _stamp(fig, watermark)
    return fig


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


# -- diagnostics ---------------------------------------------------------------------


def plot_diagnostics(df: pd.DataFrame, *, algos: Sequence[str] = ("full", "detached"),
                     team_sizes: Sequence[int] | None = None, anneal_start_frac: float = 0.8,
                     watermark: str | None = None) -> Figure:
    """TD-gradient size at the graph network, membership sharpness, effective slot count."""
    sizes = _sizes(df, team_sizes)
    rows = [("grad_gnn_td", "|| grad_GNN L_TD ||", True),
            ("mean_max_membership", "mean max membership", False),
            ("k_eff", "K_eff (slots with mass)", False)]
    fig = Figure(figsize=(5.4 * len(sizes), 9.0), layout="constrained")
    axes = fig.subplots(len(rows), len(sizes), squeeze=False)
    for j, n in enumerate(sizes):
        step_max = float(df.loc[df["n_agents"] == n, "env_step"].max())
        for i, (col, ylabel, log) in enumerate(rows):
            ax = axes[i][j]
            drew = False
            for a in algos:
                g = df[(df["algo"] == a) & (df["n_agents"] == n)]
                if g[col].notna().sum() == 0:
                    continue
                drew = True
                for _, s in g.groupby("seed"):
                    s = s.sort_values("env_step")
                    ax.plot(s["env_step"], s[col], color=_color(a), lw=0.6, alpha=0.2)
                c = agg.learning_curve(df, col, a, n, reps=300)
                ax.plot(c["env_step"], c["mean"], color=_color(a), lw=2.0, label=_label(a))
            if not drew:
                ax.text(0.5, 0.5, "not logged", transform=ax.transAxes, ha="center", color="#888888")
            if log and drew:
                ax.set_yscale("log")
            if drew:
                ax.axvline(anneal_start_frac * step_max, color="black", lw=0.8, ls=":")
            if i == 0:
                ax.set_title(f"N = {n}")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)
            _kfmt(ax)
            if i == len(rows) - 1:
                ax.set_xlabel("environment steps")
    handles = [Line2D([0], [0], color=_color(a), lw=2) for a in algos]
    fig.legend(handles, [_label(a) for a in algos], loc="outside lower center", ncol=len(algos), frameon=False)
    fig.suptitle("Training diagnostics (dotted: sharpening starts). Early collapse + saturation = training failure")
    _stamp(fig, watermark)
    return fig


# -- scaling -------------------------------------------------------------------------


def plot_scaling_gap(final: pd.DataFrame, algos: Sequence[str] = ("full", "detached"), baseline: str = "qmix",
                     *, reps: int = 2000, watermark: str | None = None) -> Figure:
    fig = Figure(figsize=(5.6, 4.4), layout="constrained")
    ax = fig.subplots()
    for k, a in enumerate(algos):
        t = agg.scaling_gap(final, a, baseline, reps=reps)
        if t.empty:
            continue
        x = t["n_agents"].to_numpy(float) + (k - (len(algos) - 1) / 2) * 0.4
        gap, lo, hi = (t[c].to_numpy(float) for c in ("gap", "ci_low", "ci_high"))
        ax.errorbar(x, gap, yerr=[gap - lo, hi - gap], marker="o",
                    color=_color(a), capsize=3, lw=1.8, label=_label(a))
    ax.axhline(0, color="black", lw=1)
    ax.set_xticks(sorted(final["n_agents"].unique()))
    ax.set_xlabel("team size N")
    ax.set_ylabel(f"IQM return gap over {_label(baseline)}")
    ax.set_title("Does the advantage grow with team size?")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)
    _stamp(fig, watermark)
    return fig


# -- everything ----------------------------------------------------------------------


def _save_fig(fig: Figure, path: Path, dpi: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    return path


def _save_table(t: pd.DataFrame, stem: Path) -> list[Path]:
    stem.parent.mkdir(parents=True, exist_ok=True)
    csv, md = stem.with_suffix(".csv"), stem.with_suffix(".md")
    t.to_csv(csv, index=False)
    md.write_text(agg.df_to_markdown(t) + "\n")
    return [csv, md]


def make_all(
    df: pd.DataFrame,
    out_dir: str | Path,
    *,
    last_k: int = 5,
    reps: int = 2000,
    fmt: str = "png",
    dpi: int = 150,
    watermark: str | None = None,
    ceilings: "float | dict[int, float] | None" = agg.KNOWN_CEILINGS,
    paired_method: str = "t",
) -> dict[str, dict]:
    """Render every figure and table the data supports.

    Returns ``{"figures": {name: path}, "tables": {name: [paths]}, "skipped": {name: reason}}``.
    """
    out = Path(out_dir)
    res: dict[str, dict] = {"figures": {}, "tables": {}, "skipped": {}}

    def fig(name: str, build, *needs: str, metric: str | None = None) -> None:
        for a in needs:
            if not (df["algo"] == a).any():
                res["skipped"][name] = f"needs method '{a}'"
                return
        if metric is not None:
            pool = df[df["algo"].isin(needs)] if needs else df
            if not pool[metric].notna().any():
                res["skipped"][name] = f"needs {metric} data" + (f" from {', '.join(needs)}" if needs else "")
                return
        res["figures"][name] = _save_fig(build(), out / f"{name}.{fmt}", dpi)

    def table(name: str, t: pd.DataFrame) -> None:
        if t.empty:
            res["skipped"][name] = "no data"
        else:
            res["tables"][name] = _save_table(t, out / name)

    ret = agg.final_scores(df, "return_mean", last_k)
    pk = agg.final_scores(df, "packages_delivered", last_k)
    ari = agg.final_scores(df, "ari_contact", last_k)
    sw = agg.final_scores(df, "switch_rate", last_k)

    fig("learning_return", lambda: plot_learning_curves(df, "return_mean", watermark=watermark, reps=reps // 2))
    fig("learning_packages", lambda: plot_learning_curves(df, "packages_delivered", watermark=watermark, reps=reps // 2))
    fig("iqm_return", lambda: plot_iqm(ret, xlabel="IQM of final return", reps=reps, watermark=watermark))
    fig("iqm_packages", lambda: plot_iqm(pk, xlabel="IQM of packages delivered", reps=reps, watermark=watermark))
    fig("paired_full_vs_detached",
        lambda: plot_paired({"return_mean": ret, "packages_delivered": pk}, method=paired_method, watermark=watermark),
        "full", "detached")
    fig("ari_curves", lambda: plot_ari_curves(df, watermark=watermark), metric="ari_contact")
    if ari.empty:
        res["skipped"]["ari_vs_return"] = "no ARI data"
    else:
        res["figures"]["ari_vs_return"] = _save_fig(plot_ari_vs_return(ari, ret, watermark=watermark),
                                                   out / f"ari_vs_return.{fmt}", dpi)
    if sw.empty:
        res["skipped"]["switch_rate"] = "no switch-rate data"
    else:
        res["figures"]["switch_rate"] = _save_fig(
            plot_iqm(sw, xlabel="IQM of switch rate", pooled=False, reps=reps, watermark=watermark),
            out / f"switch_rate.{fmt}", dpi)
    fig("diagnostics", lambda: plot_diagnostics(df, watermark=watermark), "full", metric="grad_gnn_td")
    fig("scaling_gap", lambda: plot_scaling_gap(ret, reps=reps, watermark=watermark), "full", "qmix")

    table("iqm_return", agg.iqm_table(ret, reps=reps))
    if {"full", "detached"} <= set(df["algo"]):
        paired = {"return_mean": agg.paired_differences(ret, method=paired_method),
                  "packages_delivered": agg.paired_differences(pk, method=paired_method)}
        table("paired", pd.concat([t.assign(metric=m) for m, t in paired.items()], ignore_index=True))
        crit = agg.full_beats_detached(paired)
        table("success_criteria", crit)
        table("null_result", agg.null_result_table(df, last_k=last_k, ceiling=ceilings, method=paired_method,
                                                     metric="packages_delivered"))
        table("diagnostics_runs", agg.diagnostics_summary(df, "full"))
    else:
        for name in ("paired", "success_criteria", "null_result", "diagnostics_runs"):
            res["skipped"][name] = "needs both 'full' and 'detached'"
    table("overhead", agg.overhead_table(df))
    return res
