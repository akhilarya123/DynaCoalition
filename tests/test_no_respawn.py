"""Finite package set (v5, decisions 3.29/3.31): delivered packages leave play.

Respawn is a scarcity valve -- a fresh package always appears, so "go to the
nearest" never pays for ignoring anything. With respawn off, ignoring a package
forfeits its reward permanently and the team must sequence crews.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("vmas")

import torch  # noqa: E402

from dc.contracts import ContractError, EnvSpec  # noqa: E402
from dc.envs.transport import TransportEnv, state_dim_for  # noqa: E402


def spec(n=6, m=4, T=50):
    return EnvSpec(n_agents=n, n_packages=m, obs_dim=16, state_dim=state_dim_for(n, m),
                   x_dim=7, n_actions=5, episode_limit=T, k_slots_override=m + 1)


def build(T=50, **phys):
    return TransportEnv(spec(T=T), num_envs=4, device="cpu", seed=0, **phys)


def deliver_pkg(env, k):
    sc = env.scenario
    sc.packages[k].set_pos(sc.goal_pos().clone(), batch_index=None)
    return env.step(torch.zeros((4, 6), dtype=torch.long))


def test_respawn_on_by_default_so_existing_configs_are_untouched():
    sc = build().scenario
    assert sc.package_respawn is True
    assert sc.delivery_decay_floor is None


def test_active_starts_all_true():
    env = build(); env.reset()
    assert bool(env.scenario.active.all())


def test_a_delivered_package_is_retired_and_never_counted_again():
    env = build(package_respawn=False); env.reset()
    _, _, _, info = deliver_pkg(env, 0)
    assert float(info["delivered_total"].max()) == 1.0
    assert not bool(info["active"][:, 0].any())
    before = info["delivered_total"].clone()
    for _ in range(20):
        _, _, _, info = env.step(torch.zeros((4, 6), dtype=torch.long))
    assert torch.equal(info["delivered_total"], before)


def test_retired_package_is_parked_outside_the_arena_but_on_scale():
    env = build(package_respawn=False); env.reset()
    deliver_pkg(env, 0)
    lim = env.scenario.world_semidim
    pos = env.scenario.packages[0].state.pos
    assert float(pos.abs().min()) > lim
    assert float(pos.abs().max()) <= 5 * lim


def test_with_respawn_a_package_can_be_delivered_repeatedly():
    env = build(package_respawn=True); env.reset()
    for _ in range(3):
        _, _, _, info = deliver_pkg(env, 0)
    assert float(info["delivered_total"].max()) >= 2.0
    assert bool(info["active"].all())


def test_delivering_every_package_retires_them_all():
    env = build(package_respawn=False); env.reset()
    for k in range(4):
        _, _, _, info = deliver_pkg(env, k)
    assert float(info["delivered_total"].max()) == 4.0
    assert not bool(info["active"].any())


def test_retiring_pays_no_shaping_windfall_and_leaves_no_drip():
    env = build(package_respawn=False, shaping_factor=100.0, delivery_bonus=0.0)
    env.reset()
    for _ in range(3):
        env.step(torch.zeros((4, 6), dtype=torch.long))
    deliver_pkg(env, 0)
    rs = []
    for _ in range(6):
        _, r, _, _ = env.step(torch.zeros((4, 6), dtype=torch.long))
        rs.append(float(r.reshape(-1).abs().max()))
    assert max(rs) < 50.0, f"windfall/drip after retirement: {rs}"


def test_shaping_term_of_a_retired_package_is_exactly_zero():
    env = build(package_respawn=False); env.reset()
    deliver_pkg(env, 0)
    env.step(torch.zeros((4, 6), dtype=torch.long))
    assert float(env.scenario.shaping[:, 0].abs().max()) == 0.0


def test_decay_floor_is_validated():
    with pytest.raises(ContractError):
        build(delivery_decay_floor=1.5)
    with pytest.raises(ContractError):
        build(delivery_decay_floor=-0.1)


def test_an_early_delivery_pays_more_than_a_late_one():
    def pay(wait):
        env = build(T=100, delivery_decay_floor=0.0, delivery_bonus=100.0,
                    shaping_factor=0.0, package_respawn=False)
        env.reset()
        for _ in range(wait):
            env.step(torch.zeros((4, 6), dtype=torch.long))
        _, r, _, _ = deliver_pkg(env, 0)
        return float(r.reshape(-1).max())
    assert pay(1) > pay(80)


def test_the_floor_bounds_how_far_the_bonus_can_fall():
    def pay(floor):
        env = build(T=100, delivery_decay_floor=floor, delivery_bonus=100.0,
                    shaping_factor=0.0, package_respawn=False)
        env.reset()
        for _ in range(90):
            env.step(torch.zeros((4, 6), dtype=torch.long))
        _, r, _, _ = deliver_pkg(env, 0)
        return float(r.reshape(-1).max())
    assert pay(0.5) > pay(0.0)


def test_no_decay_by_default_means_time_does_not_matter():
    def pay(wait):
        env = build(T=100, delivery_bonus=100.0, shaping_factor=0.0,
                    package_respawn=False)
        env.reset()
        for _ in range(wait):
            env.step(torch.zeros((4, 6), dtype=torch.long))
        _, r, _, _ = deliver_pkg(env, 0)
        return float(r.reshape(-1).max())
    assert abs(pay(1) - pay(80)) < 1e-4


def test_a_retired_package_is_not_dragged_back_by_the_stiction_revert():
    env = build(package_respawn=False, package_stiction_crew=[1, 3, 3, 3])
    env.reset()
    deliver_pkg(env, 0)
    lim = env.scenario.world_semidim
    for _ in range(10):
        env.step(torch.full((4, 6), 1, dtype=torch.long))
    assert float(env.scenario.packages[0].state.pos.abs().min()) > lim


def test_reset_restores_every_package():
    env = build(package_respawn=False); env.reset()
    for k in range(4):
        deliver_pkg(env, k)
    env.reset()
    assert bool(env.scenario.active.all())
    assert float(env.scenario.delivered_total.max()) == 0.0
    assert float(env.scenario._step_t.max()) == 0.0
