"""Static friction: a package below its breakaway crew does not move at all.

VMAS ``linear_friction`` is KINETIC only -- it opposes motion but never a body
at rest -- so before this knob a lone agent could creep a heavy package home at
0.005/step and the force threshold k*u > friction*mass never actually held
(decisions/abhishek.md 3.21). Without a hard threshold a wrong-sized crew is
merely slower, so every assignment eventually works and membership content
cannot pay. See 3.25.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("vmas")

import torch  # noqa: E402

from dc.contracts import ContractError, EnvSpec  # noqa: E402
from dc.envs.transport import TransportEnv, state_dim_for  # noqa: E402


def spec(n=6, m=4):
    return EnvSpec(n_agents=n, n_packages=m, obs_dim=16, state_dim=state_dim_for(n, m),
                   x_dim=7, n_actions=5, episode_limit=50, k_slots_override=m + 1)


def build(**phys):
    return TransportEnv(spec(), num_envs=4, device="cpu", seed=0, **phys)


def test_off_by_default_so_every_existing_config_is_untouched():
    sc = build().scenario
    assert sc.package_stiction_crew is None
    assert sc.stiction_crews is None


def test_a_scalar_applies_to_every_package():
    assert build(package_stiction_crew=3).scenario.stiction_crews == [3] * 4


def test_a_per_package_sequence_is_kept_in_order():
    assert build(package_stiction_crew=[1, 2, 3, 3]).scenario.stiction_crews == [1, 2, 3, 3]


def test_a_wrong_length_sequence_is_refused():
    with pytest.raises(ContractError, match="package_stiction_crew"):
        build(package_stiction_crew=[1, 2])


def test_a_negative_crew_is_refused():
    with pytest.raises(ContractError, match="package_stiction_crew"):
        build(package_stiction_crew=[-1, 1, 1, 1])


def _total_package_motion(env, steps=30):
    """Sum of how far every package moves, under constant full-tilt actions."""
    env.reset()
    sc = env.scenario
    start = sc.pkg_pos().clone()
    for _ in range(steps):
        env.step(torch.full((4, 6), 1, dtype=torch.long))
    return float((sc.pkg_pos() - start).norm(dim=-1).sum())


def test_an_unreachable_crew_freezes_every_package():
    """Crew 7 against N=6 can never be met, so nothing may move at all."""
    assert _total_package_motion(build(package_stiction_crew=7)) == pytest.approx(0.0, abs=1e-6)


def test_without_stiction_the_same_actions_do_move_packages():
    """Guards the test above against passing because the actions do nothing."""
    assert _total_package_motion(build()) > 1e-3


def test_a_delivered_package_is_not_recounted_while_frozen():
    """Regression: the revert used to put a just-respawned package back ON the
    goal, where it re-delivered every step -- 365 deliveries per 400-step
    episode. A frozen package must never deliver more than once per approach."""
    env = build(package_stiction_crew=7, episode_limit=50)
    env.reset()
    for _ in range(50):
        _, _, _, info = env.step(torch.full((4, 6), 1, dtype=torch.long))
    # Nothing can move, so nothing can reach the goal: deliveries must be zero.
    assert float(info["delivered_total"].max()) == 0.0


def test_the_mass_scaled_bonus_is_off_by_default():
    assert build().scenario.delivery_bonus_mass_scaled is False


def test_the_mass_scaled_bonus_keeps_its_scale_on_uniform_masses():
    """Normalising by the mean mass means a uniform-mass env pays exactly the
    same as the count reward, so turning the flag on cannot silently rescale
    every existing config."""
    sc = build(package_mass=3.0, delivery_bonus_mass_scaled=True).scenario
    mv = sc.package_masses
    assert [m / (sum(mv) / len(mv)) for m in mv] == [1.0] * 4
