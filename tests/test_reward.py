"""Reward options and the curriculum on the real env (gated on torch + vmas).

What these protect, in order of how much a mistake would cost:

* the agent-positioning potential must be a *potential*: approaching pays exactly the distance
  closed, going back and forth nets zero, and a respawn must not charge the crew for the
  teleport (the re-baseline). Get this wrong and delivering a package is punished.
* defaults must be the physics and reward we chose, so a bare ``TransportEnv(spec)`` is safe;
* the curriculum must stay inside the arena, off the goal, and without overlaps.

Agents are parked outside the spawn area (y = 1.15) so a respawning package cannot land on one.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vmas")

from dc.contracts import ContractError, EnvSpec  # noqa: E402
from dc.envs.labels import hit_positions  # noqa: E402
from dc.envs.transport import TransportEnv  # noqa: E402
from dc.tools.physics_probe import _set  # noqa: E402  (teleport with zero velocity, rotation, spin)

E = 4
SPEC = EnvSpec(n_agents=12, n_packages=4, obs_dim=16, state_dim=66, x_dim=7, episode_limit=80)
PACKAGES = [(-0.5, 0.0), (-0.5, -0.6), (0.0, -0.6), (0.4, -0.6)]
GOAL = (0.8, 0.8)


def _env(num_envs: int = E, seed: int = 0, **physics) -> TransportEnv:
    return TransportEnv(SPEC, num_envs=num_envs, device="cpu", seed=seed, **physics)


def _stay(env: TransportEnv):
    return torch.zeros(env.num_envs, env.spec.n_agents, dtype=torch.long)


def _arrange(env: TransportEnv) -> None:
    """A static, known layout; then two idle steps so the shaping baselines match it."""
    env.reset()
    sc = env.scenario
    for p, xy in zip(sc.packages, PACKAGES):
        _set(p, torch, xy, env.num_envs)
    _set(sc.goal, torch, GOAL, env.num_envs)
    for i, a in enumerate(sc.world.agents):
        _set(a, torch, (-0.55 + 0.1 * i, 1.15), env.num_envs)
    for _ in range(2):
        env.step(_stay(env))


def _idle(env: TransportEnv):
    return env.step(_stay(env))[3]


# -- defaults ----------------------------------------------------------------------------


def test_a_bare_env_uses_the_chosen_physics_and_reward():
    sc = _env().scenario
    assert (sc.package_mass, sc.package_friction, sc.agent_u_multiplier) == (3.0, 0.93, 2.0)
    assert (sc.shaping_factor, sc.collision_penalty) == (100.0, 0.0)
    assert (sc.agent_shaping_factor, sc.shaping_gamma, sc.spawn_radius) == (0.0, 1.0, None)


def test_friction_can_still_be_switched_off_explicitly():
    assert _env(package_friction=None).scenario.package_friction is None


def test_invalid_reward_options_are_rejected():
    with pytest.raises(ContractError):
        _env(shaping_gamma=1.5)
    with pytest.raises(ContractError):
        _env(shaping_gamma=0.0)
    with pytest.raises(ContractError):
        _env(agent_shaping_factor=-1.0)


# -- reward accounting ---------------------------------------------------------------------


@pytest.mark.parametrize("w2", [0.0, 10.0])
def test_reward_parts_sum_to_the_reward(w2):
    env = _env(agent_shaping_factor=w2)
    env.reset()
    gen = torch.Generator().manual_seed(0)
    for _ in range(20):
        act = torch.randint(0, 5, (E, 12), generator=gen)
        _, r, _, info = env.step(act)
        parts = info["reward_package"] + info["reward_agent"] + info["reward_bonus"] + info["reward_collision"]
        assert torch.allclose(r.squeeze(-1), parts, atol=1e-4)


def test_agent_term_is_off_by_default():
    env = _env()
    env.reset()
    gen = torch.Generator().manual_seed(1)
    for _ in range(10):
        info = env.step(torch.randint(0, 5, (E, 12), generator=gen))[3]
        assert float(info["reward_agent"].abs().max()) == 0.0


# -- the agent-positioning potential ---------------------------------------------------------


def _move_agent0_toward_hit(env: TransportEnv, by: float):
    """Teleport agent 0 ``by`` units along the straight line to its hit position; return its old position."""
    sc = env.scenario
    ap = sc.agent_pos()
    hit = hit_positions(ap, sc.pkg_pos(), sc.goal_pos(), sc.hit_offset)
    to = hit[:, 0] - ap[:, 0]
    new = ap[:, 0] + by * to / to.norm(dim=-1, keepdim=True)
    sc.world.agents[0].set_pos(new, batch_index=None)
    sc.world.agents[0].set_vel(torch.zeros(env.num_envs, 2), batch_index=None)
    return ap[:, 0].clone()


def test_approaching_the_hit_position_pays_exactly_the_distance_closed():
    env = _env(agent_shaping_factor=10.0)
    _arrange(env)
    assert float(_idle(env)["reward_agent"].abs().max()) < 1e-3  # baseline is settled
    _move_agent0_toward_hit(env, 0.2)
    info = _idle(env)
    assert torch.allclose(info["reward_agent"], torch.full((E,), 10.0 * 0.2), atol=0.05)
    assert float(info["reward_package"].abs().max()) < 1e-3  # nothing else moved


def test_going_forth_and_back_nets_zero_so_there_is_nothing_to_farm():
    env = _env(agent_shaping_factor=10.0)
    _arrange(env)
    old = _move_agent0_toward_hit(env, 0.2)
    forth = _idle(env)["reward_agent"]
    env.scenario.world.agents[0].set_pos(old, batch_index=None)
    env.scenario.world.agents[0].set_vel(torch.zeros(E, 2), batch_index=None)
    back = _idle(env)["reward_agent"]
    assert float(forth.min()) > 1.0 and float(back.max()) < -1.0  # each leg is paid or charged...
    assert float((forth + back).abs().max()) < 1e-3  # ...and the loop is worth exactly nothing


def test_a_respawn_does_not_charge_the_crew_for_the_teleport():
    env = _env(agent_shaping_factor=10.0)
    _arrange(env)
    sc = env.scenario
    sc.packages[0].set_pos(sc.goal_pos().clone(), batch_index=None)  # deliver package 0
    info = _idle(env)
    assert (info["delivered_now"] >= 1).all()
    after = _idle(env)  # the very next idle step: the teleport must already be baselined away
    assert float(after["reward_agent"].abs().max()) < 1e-3
    assert float(after["reward_package"].abs().max()) < 1e-3


def test_gamma_form_pays_one_minus_gamma_of_the_potential_for_standing_still():
    env = _env(agent_shaping_factor=10.0, shaping_gamma=0.99)
    _arrange(env)
    sc = env.scenario
    info = _idle(env)
    pkg_phi = ((sc.pkg_pos() - sc.goal_pos()[:, None, :]).norm(dim=-1) * sc.shaping_factor).sum(-1)
    assert torch.allclose(info["reward_package"], 0.01 * pkg_phi, rtol=1e-3, atol=1e-4)
    assert torch.allclose(info["reward_agent"], 0.01 * sc._agent_potential(), rtol=1e-3, atol=1e-4)


# -- curriculum ------------------------------------------------------------------------------------


def _ring_limits(sc):
    return sc.goal_radius + sc.pkg_circum + 0.05, 2 * sc.pkg_circum + 0.02


def test_curriculum_places_packages_in_the_ring_without_overlaps():
    env = _env(num_envs=8)
    env.set_package_spawn_radius(0.8)
    r_min, sep = _ring_limits(env.scenario)
    for _ in range(5):
        env.reset()
        sc = env.scenario
        pkg, goal = sc.pkg_pos(), sc.goal_pos()
        dist = (pkg - goal[:, None, :]).norm(dim=-1)
        assert (pkg.abs() <= 1.0 + 1e-4).all() and (dist >= r_min - 1e-4).all()
        pair = (pkg[:, :, None, :] - pkg[:, None, :, :]).norm(dim=-1) + torch.eye(4) * 10
        assert (pair >= sep - 1e-4).all()
        ring_only = env.curriculum_fallbacks == 0  # envs where nothing needed the arena-wide fallback
        assert ring_only.any() and (dist[ring_only] <= 0.8 + 1e-4).all()


def test_curriculum_applies_to_respawns():
    env = _env()
    env.set_package_spawn_radius(0.6)
    env.reset()
    sc = env.scenario
    sc.packages[0].set_pos(sc.goal_pos().clone(), batch_index=None)
    _idle(env)
    dist = (sc.pkg_pos()[:, 0] - sc.goal_pos()).norm(dim=-1)
    r_min, _ = _ring_limits(sc)
    assert (dist <= 0.6 + 1e-3).all() and (dist >= r_min - 1e-3).all()


def test_clearing_the_radius_restores_arena_wide_spawns():
    env = _env(num_envs=16)
    env.set_package_spawn_radius(0.5)
    env.reset()
    env.set_package_spawn_radius(None)
    assert env.package_spawn_radius is None
    far = 0.0
    for _ in range(3):
        env.reset()
        far = max(far, float((env.scenario.pkg_pos() - env.scenario.goal_pos()[:, None, :]).norm(dim=-1).max()))
    assert far > 0.9  # 192 samples: arena-wide spawns reach well beyond the curriculum ring


def test_curriculum_layout_ignores_the_global_rng():
    torch.manual_seed(0)
    torch.rand(5)
    a = _env(seed=3)
    a.set_package_spawn_radius(0.8)
    pa = a.reset()["positions"], a.scenario.pkg_pos().clone()
    torch.manual_seed(1)
    torch.rand(900)
    b = _env(seed=3)
    b.set_package_spawn_radius(0.8)
    torch.rand(77)
    pb = b.reset()["positions"], b.scenario.pkg_pos().clone()
    assert torch.equal(pa[0], pb[0]) and torch.equal(pa[1], pb[1])


def test_too_small_a_ring_degrades_gracefully_and_is_counted():
    spec = EnvSpec(n_agents=24, n_packages=8, obs_dim=16, state_dim=130, x_dim=7, episode_limit=10)
    env = TransportEnv(spec, num_envs=8, device="cpu", seed=0)
    env.set_package_spawn_radius(0.35)  # eight packages cannot fit in this ring
    env.reset()
    sc = env.scenario
    assert float(env.curriculum_fallbacks.sum()) > 0
    assert torch.isfinite(sc.pkg_pos()).all() and (sc.pkg_pos().abs() <= 1.0 + 1e-4).all()


def test_bad_spawn_radii_are_rejected():
    env = _env()
    for bad in (0.0, -0.3):
        with pytest.raises(ContractError):
            env.set_package_spawn_radius(bad)
    env.set_package_spawn_radius(0.7)
    env.set_package_spawn_radius(None)
