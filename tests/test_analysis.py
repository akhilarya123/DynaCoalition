"""Analysis code on synthetic CSVs. Set 5 "done when": every report figure renders.

Skipped where pandas or matplotlib are missing (they are in the ``analysis`` extra).
"""

from __future__ import annotations

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")

from dc.analysis import aggregate as agg  # noqa: E402
from dc.analysis.plots import make_all  # noqa: E402
from dc.analysis.synthetic import SCENARIOS, make_synthetic_metrics, write_synthetic_runs  # noqa: E402
from dc.contracts import METRICS_COLUMNS, ContractError  # noqa: E402

FIGURES = {"learning_return", "learning_packages", "iqm_return", "iqm_packages",
           "paired_full_vs_detached", "ari_curves", "ari_vs_return", "switch_rate",
           "diagnostics", "scaling_gap"}
TABLES = {"iqm_return", "paired", "success_criteria", "overhead", "null_result", "diagnostics_runs"}


@pytest.fixture(scope="module")
def wins():
    return make_synthetic_metrics(scenario="full_wins")


def _scenario(name):
    return make_synthetic_metrics(scenario=name, algos=("qmix", "detached", "full"))


# -- IQM and bootstrap -----------------------------------------------------------


def test_iqm_trims_a_quarter_from_each_end():
    assert agg.iqm([1, 2, 3, 4, 5, 6, 7, 8]) == pytest.approx(4.5)  # mean of 3..6
    assert agg.iqm([1, 2, 3, 4, 100]) == pytest.approx(3.0)  # drops 1 and 100
    assert agg.iqm([7.0]) == 7.0


def test_iqm_matches_rliable_where_it_imports():
    try:
        from rliable import metrics
    except Exception:  # not installed, or broken by pandas 3 (see aggregate.py)
        pytest.skip("rliable unavailable")
    x = np.random.default_rng(0).normal(size=(7, 3))
    assert agg.iqm(x.ravel()) == pytest.approx(metrics.aggregate_iqm(x))


def test_bootstrap_ci_has_roughly_nominal_coverage():
    rng = np.random.default_rng(0)
    hits = 0
    for t in range(100):
        x = rng.normal(10.0, 2.0, 30)  # true IQM of a normal is its mean
        _, lo, hi = agg.stratified_iqm_ci([x], reps=300, rng=np.random.default_rng(t))
        hits += lo <= 10.0 <= hi
    assert hits >= 80  # nominal 95; loose because percentile CIs undercover a little


def test_bootstrap_is_stratified_not_pooled():
    # Stratum A is all 0s, stratum B all 10s. Resampling within each keeps exactly half of
    # the pooled draws at 0, so the pooled IQM never moves; unstratified resampling would.
    est, lo, hi = agg.stratified_iqm_ci([np.zeros(5), np.full(5, 10.0)], reps=500)
    assert est == pytest.approx(5.0) and lo == pytest.approx(5.0) and hi == pytest.approx(5.0)


def test_bootstrap_is_reproducible_with_a_seeded_generator():
    x = np.arange(10.0)
    a = agg.stratified_iqm_ci([x], reps=200, rng=np.random.default_rng(1))
    assert a == agg.stratified_iqm_ci([x], reps=200, rng=np.random.default_rng(1))


def test_empty_input_is_rejected():
    with pytest.raises(ContractError):
        agg.stratified_iqm_ci([])


# -- scores ----------------------------------------------------------------------


def _hand(rows):
    return pd.DataFrame(rows, columns=["run_id", "algo", "n_agents", "seed", "env_step", "return_mean"])


def test_final_scores_average_the_last_k_nonempty_evaluations():
    df = _hand([("r", "qmix", 12, 0, s, v) for s, v in
                [(1, 0.0), (2, 10.0), (3, 20.0), (4, 30.0), (5, np.nan)]])
    out = agg.final_scores(df.reindex(columns=["run_id", "algo", "n_agents", "seed", "env_step", "return_mean"]).assign(
        **{c: np.nan for c in METRICS_COLUMNS if c not in df.columns}), "return_mean", last_k=2)
    assert out["score"].iloc[0] == pytest.approx(25.0)  # mean(20, 30); the NaN is skipped
    assert out["n_evals"].iloc[0] == 2


def test_methods_without_a_metric_have_no_score_rows(wins):
    ari = agg.final_scores(wins, "ari_contact")
    assert set(ari["algo"]) == set(wins["algo"]) - {"qmix", "vdn"}


def test_normalize_scores_maps_each_team_size_onto_unit_range(wins):
    norm = agg.normalize_scores(agg.final_scores(wins, "return_mean"))
    for _, g in norm.groupby("n_agents"):
        assert g["score_norm"].min() == pytest.approx(0.0) and g["score_norm"].max() == pytest.approx(1.0)


# -- paired differences ------------------------------------------------------------


def test_paired_difference_finds_a_planted_effect(wins):
    t = agg.paired_differences(agg.final_scores(wins, "return_mean"))
    assert (t["mean_diff"] > 0).all() and (t["ci_low"] > 0).all() and t["excludes_zero"].all()
    assert (t["wins"] == 5).all()


def test_paired_difference_reports_no_effect_under_the_null():
    df = make_synthetic_metrics(scenario="null", algos=("detached", "full"))
    t = agg.paired_differences(agg.final_scores(df, "return_mean"))
    assert not t["excludes_zero"].any()


def test_pairing_is_tighter_than_ignoring_it(wins):
    final = agg.final_scores(wins, "return_mean")
    paired = agg.paired_differences(final)
    unpaired = agg.scaling_gap(final, "full", "detached")  # resamples the two methods independently
    pw = (paired["ci_high"] - paired["ci_low"]).to_numpy()
    uw = (unpaired["ci_high"] - unpaired["ci_low"]).to_numpy()
    assert (pw < uw).all()  # shared seed difficulty cancels in the paired difference


def test_single_pair_gives_no_ci_instead_of_a_fake_one():
    final = agg.final_scores(make_synthetic_metrics(algos=("detached", "full"), team_sizes=(12,), seeds=(0,)),
                             "return_mean")
    t = agg.paired_differences(final)
    assert t["n_pairs"].iloc[0] == 1 and np.isnan(t["ci_low"].iloc[0])


def test_full_beats_detached_criterion_needs_one_size_with_ci_above_zero(wins):
    final = agg.final_scores(wins, "return_mean")
    crit = agg.full_beats_detached({"return_mean": agg.paired_differences(final)})
    assert crit["met"].any()
    null = make_synthetic_metrics(scenario="null", algos=("detached", "full"))
    crit0 = agg.full_beats_detached({"return_mean": agg.paired_differences(agg.final_scores(null, "return_mean"))})
    assert not crit0["met"].any()


def test_scaling_gap_over_qmix_grows_with_team_size(wins):
    gap = agg.scaling_gap(agg.final_scores(wins, "return_mean"), "full", "qmix").set_index("n_agents")
    assert gap["gap"].loc[12] > 0 and gap["gap"].loc[24] > gap["gap"].loc[12]


# -- curves and overhead ---------------------------------------------------------------


def test_learning_curve_has_a_band_around_the_mean(wins):
    c = agg.learning_curve(wins, "return_mean", "full", 12, reps=300)
    assert (c["n_seeds"] == 5).all()
    assert ((c["ci_low"] <= c["mean"]) & (c["mean"] <= c["ci_high"])).all()
    assert c["mean"].iloc[-1] > c["mean"].iloc[0]  # it learns


def test_learning_curve_tolerates_a_missing_evaluation():
    df = make_synthetic_metrics(algos=("full",), team_sizes=(12,), seeds=(0, 1, 2))
    df = df.drop(df[(df["seed"] == 1) & (df["env_step"] == 100_000)].index)
    c = agg.learning_curve(df, "return_mean", "full", 12, reps=100)
    assert c.loc[c["env_step"] == 100_000, "n_seeds"].iloc[0] == 2
    assert np.isfinite(c["mean"]).all()


def test_overhead_recovers_the_planted_ratios(wins):
    t = agg.overhead_table(wins).set_index(["algo", "n_agents"])
    assert t.loc[("qmix", 12), "x_qmix"] == pytest.approx(1.0)
    assert t.loc[("full", 12), "x_qmix"] == pytest.approx(1.6, abs=0.1)
    assert t.loc[("vdn", 24), "x_qmix"] < 1.0


# -- diagnostics and the Section 8 reading ------------------------------------------------


def test_saturation_scenario_is_flagged_and_healthy_runs_are_not():
    sat = agg.diagnostics_summary(_scenario("saturation"))
    assert len(sat) == 10 and sat["saturation_suspected"].all()
    ok = agg.diagnostics_summary(_scenario("full_wins"))
    assert not ok["saturation_suspected"].any() and ok["has_diagnostics"].all()


def test_missing_diagnostics_do_not_raise_flags(wins):
    blank = wins.copy()
    blank[["grad_gnn_td", "mean_max_membership", "k_eff"]] = np.nan
    d = agg.diagnostics_summary(blank)
    assert not d["has_diagnostics"].any() and not d["saturation_suspected"].any()


@pytest.mark.parametrize("scenario,expected", [
    ("full_wins", "Full beats Detached"),
    ("null", "reportable null"),
    ("saturation", "saturation"),
    ("env_fails", "Environment problem"),
])
def test_null_result_reading_matches_the_planted_scenario(scenario, expected):
    t = agg.null_result_table(_scenario(scenario), reps=1000)
    assert len(t) == 2
    assert t["reading"].str.contains(expected).all(), t["reading"].tolist()


def test_unequal_budgets_are_refused_rather_than_read():
    """Regression: resuming only some arms made full - qmix look significant.

    decisions/abhishek.md Section 3.16 -- full and poscluster were extended to 3M
    while qmix stayed at 2M, and the table happily reported a significant CI that
    was purely the extra compute.
    """
    df = _scenario("full_wins")
    full = df["algo"] == "full"
    df.loc[full, "env_step"] = df.loc[full, "env_step"] * 2      # full trained twice as long
    t = agg.null_result_table(df, reps=500)
    assert t["reading"].str.contains("UNEQUAL BUDGETS").all(), t["reading"].tolist()


def test_budget_skew_is_zero_when_every_arm_matches():
    df = _scenario("full_wins")
    n = int(df["n_agents"].iloc[0])
    assert agg.budget_skew(df, ["full", "detached", "qmix"], n) == pytest.approx(0.0)


def test_absolute_threshold_mislabels_a_small_team_and_ceiling_fixes_it():
    """The 0.5 default is an N=12 number; at N=6 it calls a learning QMIX dead."""
    df = _scenario("null")
    # QMIX at 0.225 packages: 30% of the N=6 scripted ceiling of 0.75, i.e. learning.
    df.loc[df["algo"] == "qmix", "packages_delivered"] = 0.225
    df.loc[df["algo"].isin(["full", "detached"]), "packages_delivered"] = 0.60

    absolute = agg.null_result_table(df, reps=500)
    assert absolute["reading"].str.contains("Environment problem").all()

    scaled = agg.null_result_table(df, ceiling=0.75, reps=500)
    assert not scaled["reading"].str.contains("Environment problem").any(), \
        scaled["reading"].tolist()


def test_a_method_that_fails_while_qmix_learns_is_called_a_bug_suspect():
    df = _scenario("full_wins")
    df.loc[df["algo"] == "full", ["return_mean", "packages_delivered"]] = 0.0
    t = agg.null_result_table(df, reps=500)
    assert t["reading"].str.contains("implementation bug").all()


# -- loading -----------------------------------------------------------------------------------


def test_load_metrics_round_trips_a_root_of_runs(tmp_path, wins):
    small = dict(algos=("qmix", "full"), team_sizes=(12,), seeds=(0, 1))
    write_synthetic_runs(tmp_path, **small)
    loaded = agg.load_metrics(tmp_path)
    ref = make_synthetic_metrics(**small)
    assert loaded.shape == ref.shape and list(loaded.columns) == list(METRICS_COLUMNS)
    assert loaded["return_mean"].sum() == pytest.approx(ref["return_mean"].sum())
    first = tmp_path / "synth_qmix_n12_s0" / "metrics.csv"  # explicit: glob order is arbitrary
    other = tmp_path / "synth_full_n12_s1"
    assert agg.load_metrics(first)["run_id"].nunique() == 1
    assert agg.load_metrics([first, other])["run_id"].nunique() == 2


def test_load_metrics_rejects_foreign_columns_and_duplicates(tmp_path):
    bad = tmp_path / "a" / "metrics.csv"
    bad.parent.mkdir()
    bad.write_text("run_id,algo,surprise\nr,qmix,1\n")
    with pytest.raises(ContractError, match="outside the schema"):
        agg.load_metrics(bad)
    write_synthetic_runs(tmp_path / "b", algos=("qmix",), team_sizes=(12,), seeds=(0,))
    f = next((tmp_path / "b").glob("*/metrics.csv"))
    with pytest.raises(ContractError, match="duplicate"):
        agg.load_metrics([f, f])


def test_load_metrics_fills_missing_columns_with_nan(tmp_path):
    p = tmp_path / "m.csv"
    p.write_text("run_id,algo,n_agents,seed,env_step,return_mean\nr,qmix,12,0,10000,1.5\n")
    df = agg.load_metrics(p)
    assert list(df.columns) == list(METRICS_COLUMNS) and df["ari_contact"].isna().all()


def test_empty_directory_is_rejected(tmp_path):
    with pytest.raises(ContractError):
        agg.load_metrics(tmp_path)


# -- synthetic data -----------------------------------------------------------------------------------


def test_synthetic_data_is_deterministic_and_clearly_marked():
    a = make_synthetic_metrics(algos=("qmix", "full"), seeds=(0, 1))
    b = make_synthetic_metrics(algos=("qmix", "full"), seeds=(0, 1))
    pd.testing.assert_frame_equal(a, b)
    assert a["run_id"].str.startswith("synth_").all()
    assert list(a.columns) == list(METRICS_COLUMNS)


def test_unknown_scenario_is_rejected():
    with pytest.raises(ValueError):
        make_synthetic_metrics(scenario="wishful")
    assert set(SCENARIOS) == {"full_wins", "null", "saturation", "env_fails"}


def test_nobody_learns_in_the_env_fails_scenario():
    df = _scenario("env_fails")
    assert agg.final_scores(df, "packages_delivered")["score"].max() < 0.5


# -- tables and figures ----------------------------------------------------------------------------------


def test_markdown_writer_formats_a_table():
    md = agg.df_to_markdown(pd.DataFrame({"algo": ["full"], "x": [1.23456], "n": [5]}))
    assert md.splitlines() == ["| algo | x | n |", "|---|---|---|", "| full | 1.23 | 5 |"]


def test_every_report_figure_and_table_renders_from_synthetic_csvs(tmp_path, wins):
    res = make_all(wins, tmp_path, reps=200, dpi=60, watermark="SYNTHETIC")
    assert res["skipped"] == {}
    assert set(res["figures"]) == FIGURES and set(res["tables"]) == TABLES
    for path in res["figures"].values():
        assert path.exists() and path.stat().st_size > 5_000
    for paths in res["tables"].values():
        assert all(p.exists() and p.stat().st_size > 0 for p in paths)


def test_figures_also_render_for_the_failure_scenarios(tmp_path):
    for name in ("null", "saturation", "env_fails"):
        res = make_all(make_synthetic_metrics(scenario=name), tmp_path / name, reps=100, dpi=40)
        assert set(res["figures"]) == FIGURES, name


def test_partial_results_render_what_they_can_and_say_what_they_skipped(tmp_path):
    part = make_synthetic_metrics(algos=("qmix", "full"), team_sizes=(12,), seeds=(0, 1, 2))
    res = make_all(part, tmp_path, reps=100, dpi=40)
    assert "learning_return" in res["figures"] and "iqm_return" in res["figures"]
    assert "needs method 'detached'" in res["skipped"]["paired_full_vs_detached"]
    assert "needs both" in res["skipped"]["null_result"]


def test_qmix_only_results_still_render_curves(tmp_path):
    only = make_synthetic_metrics(algos=("qmix",), team_sizes=(12,), seeds=(0, 1, 2))
    res = make_all(only, tmp_path, reps=100, dpi=40)
    assert "learning_return" in res["figures"] and "ari_curves" in res["skipped"]


def test_the_cli_runs_end_to_end_on_synthetic_data(tmp_path, capsys):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "make_figures.py"
    spec = importlib.util.spec_from_file_location("make_figures", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--synthetic", "--out", str(tmp_path), "--reps", "100"]) == 0
    assert "SKIPPED" not in capsys.readouterr().out
    assert (tmp_path / "iqm_return.png").exists()
