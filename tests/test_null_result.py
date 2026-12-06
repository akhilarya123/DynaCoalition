"""The Section 8 reading, per-size ceilings, paired t intervals, and --ceiling.

Why this file exists. ``null_result_table`` printed false conclusions at N=6 (scripted ceiling 0.75),
where an absolute "QMIX learns above 0.5 packages" threshold is wrong; the first fix covered the QMIX
branch but left the "Full does not learn" branch on the absolute number, and the contrast was also
computed on return while the ceiling is in packages. Each test below pins one of those.

These live in their own file so they do not collide with edits to ``test_analysis.py``.
"""

from __future__ import annotations

import statistics as st

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("matplotlib")

from dc.analysis import aggregate as agg  # noqa: E402
from dc.analysis.synthetic import make_synthetic_metrics  # noqa: E402
from dc.contracts import ContractError  # noqa: E402

CEIL6 = {6: 0.75}


def _world(scenario="null", scale=1.0, algos=("qmix", "detached", "full"), team_sizes=(12,)):
    """Synthetic metrics with packages_delivered rescaled, to mimic a small-ceiling team size."""
    df = make_synthetic_metrics(scenario=scenario, algos=algos, team_sizes=team_sizes)
    df["packages_delivered"] = df["packages_delivered"] * scale
    return df


def _reading(df, **kw):
    return agg.null_result_table(df, reps=500, metric="packages_delivered", **kw)["reading"].iloc[0]


# -- the false conclusions -----------------------------------------------------------------------


def test_small_ceiling_team_size_is_not_called_an_environment_problem():
    df = _world(scale=0.06)  # QMIX ~0.22 against a ceiling of 0.75: learning fine
    assert "Environment problem" in _reading(df.assign(n_agents=12), ceiling=None)  # the old absolute test
    assert "Environment problem" not in _reading(df, ceiling={12: 0.75})


def test_full_scoring_above_qmix_is_not_called_a_bug_just_because_it_is_below_half_a_package():
    df = _world(scale=0.06)  # Full ~0.26 > QMIX ~0.23, both far below the absolute 0.5
    reading = _reading(df, ceiling={12: 0.75})
    assert "suspect a method" not in reading
    assert "reportable null" in reading


def test_a_full_that_really_fails_is_still_flagged_when_qmix_learns():
    df = _world(scale=0.06)
    df.loc[df["algo"] == "full", ["return_mean", "packages_delivered"]] = 0.0
    assert "implementation bug" in _reading(df, ceiling={12: 0.75})


def test_a_qmix_that_really_fails_is_still_an_environment_problem():
    df = _world(scale=0.006)  # QMIX ~0.02 = 3% of the ceiling
    assert "Environment problem" in _reading(df, ceiling={12: 0.75})


def test_ceilings_are_per_team_size():
    df = _world(scale=1.0, team_sizes=(6, 12))
    # The generator's N=6 returns are half of N=12's, so scale each size to a QMIX of ~0.22 packages.
    # Against N=6's ceiling of 0.75 that is 30% (learning); against N=12's 2.88 it is 8% (not learning).
    df.loc[df["n_agents"] == 6, "packages_delivered"] *= 0.12
    df.loc[df["n_agents"] == 12, "packages_delivered"] *= 0.06
    t = agg.null_result_table(df, reps=300, metric="packages_delivered", ceiling={6: 0.75, 12: 2.88})
    by_n = dict(zip(t["n_agents"], t["reading"]))
    assert "Environment problem" not in by_n[6] and "Environment problem" in by_n[12]


def test_a_team_size_without_a_known_ceiling_falls_back_to_the_absolute_threshold():
    df = _world(scale=1.0)  # QMIX well above 0.5 packages
    assert "Environment problem" not in _reading(df, ceiling={6: 0.75})  # no entry for 12 -> absolute rule


def test_default_behaviour_without_a_ceiling_is_unchanged():
    assert "Environment problem" in _reading(_world(scenario="env_fails"))
    assert "Full beats Detached" in _reading(_world(scenario="full_wins"))


# -- budgets ---------------------------------------------------------------------------------------


def _truncate(df, algo, last_step):
    return df.drop(df[(df["algo"] == algo) & (df["env_step"] > last_step)].index)


def test_full_vs_detached_is_refused_when_their_budgets_differ():
    df = _truncate(_world(scenario="full_wins"), "full", 300_000)  # full ran 60% as long
    assert "UNEQUAL BUDGETS" in _reading(df, ceiling={12: 2.88})


def test_a_qmix_budget_mismatch_does_not_throw_away_a_valid_full_vs_detached_contrast():
    df = _truncate(_world(scenario="full_wins"), "qmix", 300_000)
    reading = _reading(df, ceiling={12: 2.88})
    assert "UNEQUAL BUDGETS" not in reading and "Full beats Detached" in reading


def test_a_short_qmix_that_fails_is_inconclusive_not_an_environment_problem():
    df = _truncate(_world(scale=0.006), "qmix", 300_000)
    reading = _reading(df, ceiling={12: 0.75})
    assert "Inconclusive" in reading and "Environment problem" not in reading


def test_budget_skew_measures_the_spread_between_arms():
    df = _truncate(_world(), "full", 250_000)
    assert agg.budget_skew(df, ["full", "detached"], 12) == pytest.approx(0.5)
    assert agg.budget_skew(df, ["detached", "qmix"], 12) == 0.0
    assert agg.budget_skew(df, ["full"], 12) == 0.0  # nothing to compare


# -- power -------------------------------------------------------------------------------------------


def test_a_null_with_a_wide_interval_is_reported_as_underpowered():
    reading = _reading(_world(scale=0.06), ceiling={12: 0.75})
    # Not a statement about this synthetic data's width; it must follow the numbers it prints.
    t = agg.null_result_table(_world(scale=0.06), reps=500, metric="packages_delivered", ceiling={12: 0.75})
    rel = float(t["ci_halfwidth_vs_ceiling"].iloc[0])
    assert ("UNDERPOWERED" in reading) == (rel > 0.25)


def test_the_ceiling_comparison_is_skipped_when_the_contrast_is_on_return():
    t = agg.null_result_table(_world(scale=0.06), reps=300, metric="return_mean", ceiling={12: 0.75})
    assert np.isnan(t["ci_halfwidth_vs_ceiling"].iloc[0])  # return and packages are different units


# -- paired t interval -----------------------------------------------------------------------------------


def _final(full, detached, n=12):
    rows = []
    for algo, vals in (("full", full), ("detached", detached)):
        for seed, v in enumerate(vals):
            rows.append({"run_id": f"{algo}{seed}", "algo": algo, "n_agents": n, "seed": seed,
                         "score": v, "n_evals": 5})
    return pd.DataFrame(rows)


FULL, DET = [1.0, 1.2, 0.9, 1.1, 1.3], [0.9, 1.0, 1.0, 0.8, 1.0]


def test_paired_t_interval_equals_the_textbook_formula():
    d = [f - e for f, e in zip(FULL, DET)]
    m, se = st.mean(d), st.stdev(d) / len(d) ** 0.5
    row = agg.paired_differences(_final(FULL, DET)).iloc[0]
    assert row["mean_diff"] == pytest.approx(m)
    assert row["ci_low"] == pytest.approx(m - 2.776 * se, abs=1e-3)
    assert row["ci_high"] == pytest.approx(m + 2.776 * se, abs=1e-3)
    assert row["se"] == pytest.approx(se) and row["wins"] == 4 and not row["excludes_zero"]


def test_t_and_bootstrap_agree_on_the_estimate_but_the_t_interval_is_wider_at_n5():
    f = _final(FULL, DET)
    t, b = agg.paired_differences(f).iloc[0], agg.paired_differences(f, method="bootstrap", reps=4000).iloc[0]
    assert t["mean_diff"] == pytest.approx(b["mean_diff"])
    assert (t["ci_high"] - t["ci_low"]) > (b["ci_high"] - b["ci_low"])  # the bootstrap undercovers at n = 5


def test_bonferroni_widens_the_interval_by_the_ratio_of_t_quantiles():
    pytest.importorskip("scipy")
    f = _final(FULL, DET)
    one, many = agg.paired_differences(f).iloc[0], agg.paired_differences(f, n_comparisons=11).iloc[0]
    assert (many["ci_high"] - many["ci_low"]) / (one["ci_high"] - one["ci_low"]) == pytest.approx(5.747 / 2.776, rel=1e-3)


def test_minimum_detectable_effect_is_the_sum_of_the_two_quantiles_times_the_standard_error():
    pytest.importorskip("scipy")
    row = agg.paired_differences(_final(FULL, DET)).iloc[0]
    assert row["mde"] == pytest.approx((2.776 + 0.941) * row["se"], rel=1e-2)


def test_invalid_interval_arguments_are_rejected():
    f = _final(FULL, DET)
    with pytest.raises(ContractError):
        agg.paired_differences(f, method="wald")
    with pytest.raises(ContractError):
        agg.paired_differences(f, n_comparisons=0)


def test_the_reported_cis_reproduce_abhisheks_ladder_numbers_from_the_t_formula():
    """full - detached @2M was reported as +0.018 [-0.384, +0.419] (t, n=5): half-width 0.4015."""
    se = 0.4015 / 2.776
    pytest.importorskip("scipy")
    mde = (2.776 + 0.941) * se
    assert mde == pytest.approx(0.54, abs=0.01)  # about 72% of the N=6 ceiling of 0.75


# -- make_figures --ceiling -----------------------------------------------------------------------------------


def _cli():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "scripts" / "make_figures.py"
    spec = importlib.util.spec_from_file_location("make_figures_cli", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_ceiling_flag_parses_and_runs(tmp_path, capsys):
    mod = _cli()
    assert mod._parse_ceilings(["12=2.88", "6=0.75"]) == {12: 2.88, 6: 0.75}
    assert mod.main(["--synthetic", "--out", str(tmp_path), "--reps", "100", "--ceiling", "12=2.88"]) == 0
    assert "null_result" in capsys.readouterr().out


def test_ceiling_flag_rejects_malformed_values():
    with pytest.raises(SystemExit):
        _cli()._parse_ceilings(["twelve=2.88"])
    with pytest.raises(SystemExit):
        _cli()._parse_ceilings(["12:2.88"])


def test_make_all_uses_the_known_ceilings_by_default(tmp_path):
    from dc.analysis.plots import make_all

    df = make_synthetic_metrics(scenario="null", algos=("qmix", "detached", "full"), team_sizes=(12,))
    res = make_all(df, tmp_path, reps=100, dpi=40)
    table = pd.read_csv(res["tables"]["null_result"][0])
    assert table["ceiling"].iloc[0] == agg.KNOWN_CEILINGS[12]
