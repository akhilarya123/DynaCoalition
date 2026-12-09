"""The 3.38 observability channels: crew, mass, package identity, other agents.

The completed v4 ladder (3.35) found all five arms within 0.22 deliveries of
each other, including an `oracle` handed the true grouping. Reading the
observation explains it: v4's premise is crews of [1,2,3,3], and NOTHING in the
method could see a crew requirement -- not the policy, and not the graph net
that produces `S`. Packages were also sorted by DISTANCE, so an agent had no
stable identity for one, and no agent could see any other agent at all.

These tests lock three things: the flags are off by default so every pre-3.38
config is byte-identical; when on, each channel carries the value it claims to;
and `x` carries them too, because a policy that can see mass while `S` cannot
leaves the membership network exactly as blind as before.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("vmas")

import torch  # noqa: E402

from dc.contracts import ContractError, EnvSpec  # noqa: E402
from dc.envs.transport import (  # noqa: E402
    OBS_FLAGS,
    TransportEnv,
    obs_dim_for,
    obs_dims_from_physics,
    state_dim_for,
    x_dim_for,
)

N, M = 6, 4
MASSES = [1.5, 3.0, 4.5, 4.5]
CREWS = [1, 2, 3, 3]
ALL_ON = dict(obs_all_packages=True, obs_package_attrs=True,
              obs_crew_count=True, obs_other_agents=True)
PHYS = dict(package_mass=MASSES, package_stiction_crew=CREWS, **ALL_ON)


def spec(obs_dim, x_dim, n=N, m=M):
    return EnvSpec(n_agents=n, n_packages=m, obs_dim=obs_dim,
                   state_dim=state_dim_for(n, m), x_dim=x_dim, n_actions=5,
                   episode_limit=50, k_slots_override=m + 1)


def build(**phys):
    o, x = obs_dims_from_physics(phys, N, M)
    return TransportEnv(spec(o, x), num_envs=4, device="cpu", seed=0, **phys)


# ----------------------------------------------------------------- arithmetic
def test_every_flag_off_reproduces_the_historical_widths():
    """The whole point of gating: pre-3.38 configs must not move."""
    assert obs_dim_for(2) == 16          # 4 + 6k
    assert x_dim_for() == 7
    assert obs_dims_from_physics({"obs_k_packages": 2}, N, M) == (16, 7)


def test_each_flag_adds_exactly_what_it_claims():
    base = obs_dim_for(2, n_packages=M, n_agents=N)
    assert base == 16
    assert obs_dim_for(2, n_packages=M, n_agents=N, all_packages=True) == 4 + 6 * M
    assert obs_dim_for(2, n_packages=M, n_agents=N, package_attrs=True) == 16 + 2 * 2
    assert obs_dim_for(2, n_packages=M, n_agents=N, crew_count=True) == 16 + 1 * 2
    assert obs_dim_for(2, n_packages=M, n_agents=N, other_agents=True) == 16 + 4 * (N - 1)
    assert obs_dims_from_physics({"obs_k_packages": 2, **ALL_ON}, N, M) == (60, 10)


def test_the_helpers_refuse_to_guess():
    with pytest.raises(ContractError):
        obs_dim_for(2, all_packages=True)          # needs n_packages
    with pytest.raises(ContractError):
        obs_dim_for(2, other_agents=True)          # needs n_agents


def test_the_env_emits_exactly_the_width_the_helper_promises():
    env = build(**PHYS)
    d = env.reset()
    assert d["obs"].shape[-1] == 60
    assert d["agent_features"].shape[-1] == 10


def test_a_config_that_disagrees_with_its_flags_is_rejected():
    with pytest.raises(ContractError, match="obs_dim must be 60"):
        TransportEnv(spec(16, 10), num_envs=2, device="cpu", seed=0, **PHYS)
    with pytest.raises(ContractError, match="x_dim=10"):
        TransportEnv(spec(60, 7), num_envs=2, device="cpu", seed=0, **PHYS)


# ----------------------------------------------------------------- channels
def _pkg_block(obs, agent, j, width=9):
    return obs[:, agent, 4 + width * j: 4 + width * (j + 1)]


def test_crew_and_mass_are_normalised_and_land_on_the_right_package():
    d = build(**PHYS).reset()
    for j in range(M):
        blk = _pkg_block(d["obs"], 0, j)
        assert torch.allclose(blk[:, 6], torch.full((4,), CREWS[j] / N), atol=1e-6)
        assert torch.allclose(blk[:, 7], torch.full((4,), MASSES[j] / max(MASSES)), atol=1e-6)


def test_every_agent_sees_the_same_crew_and_mass_for_a_given_package():
    """These are package properties, not viewpoints -- they must not vary by agent."""
    d = build(**PHYS).reset()
    for j in range(M):
        attrs = torch.stack([_pkg_block(d["obs"], i, j)[:, 6:8] for i in range(N)])
        assert torch.allclose(attrs, attrs[0].expand_as(attrs), atol=1e-6)


def test_package_identity_is_stable_across_steps():
    """With obs_all_packages the block index IS the package index, so the crew
    channel for slot j never changes even as agents move and distances reorder.
    Under the default distance-sorted path it does."""
    env = build(**PHYS)
    env.reset()
    seen = []
    for _ in range(6):
        d, *_ = env.step(torch.randint(0, 5, (4, N)))
        seen.append(torch.stack([_pkg_block(d["obs"], 0, j)[:, 6] for j in range(M)]))
    for later in seen[1:]:
        assert torch.allclose(later, seen[0], atol=1e-6)


def test_contact_count_matches_the_ground_truth_labels():
    """The observed count must agree with the labels the stiction rule and the
    oracle use, or the three disagree about who is on what."""
    env = build(**PHYS)
    env.reset()
    for _ in range(5):
        d, *_ = env.step(torch.randint(0, 5, (4, N)))
        gt = d["gt_coalitions"]                       # (E,N)
        for j in range(M):
            want = (gt == (j + 1)).sum(-1).float() / N
            got = _pkg_block(d["obs"], 0, j)[:, 8]
            assert torch.allclose(got, want, atol=1e-6)


def test_other_agent_block_is_relative_and_excludes_self():
    env = build(**PHYS)
    d = env.reset()
    pos = env.scenario.agent_pos()                    # (E,N,2)
    others = d["obs"][:, :, 4 + 9 * M:].reshape(4, N, N - 1, 4)
    for i in range(N):
        js = [j for j in range(N) if j != i]
        for slot, j in enumerate(js):
            assert torch.allclose(others[:, i, slot, :2], pos[:, j] - pos[:, i], atol=1e-5)
    # self is never in the block: no slot is identically zero for every env
    assert not torch.allclose(others[..., :2], torch.zeros_like(others[..., :2]))


def test_x_carries_the_same_channels_so_the_graph_net_is_not_blind():
    """The whole point of 3.38. If x stops at 7 dims, S still cannot see a crew
    requirement and nothing about the membership network has changed."""
    env = build(**PHYS)
    d = env.reset()
    x = d["agent_features"]
    assert x.shape[-1] == 10
    nearest = env.scenario._nearest_k(env.scenario.agent_pos())[1][..., 0]   # (E,N)
    crew = torch.tensor([c / N for c in CREWS])[nearest]
    mass = torch.tensor([m / max(MASSES) for m in MASSES])[nearest]
    assert torch.allclose(x[..., 7], crew, atol=1e-6)
    assert torch.allclose(x[..., 8], mass, atol=1e-6)


def test_flags_are_independent():
    """Turning one on must not drag the others in."""
    env = build(package_mass=MASSES, package_stiction_crew=CREWS, obs_other_agents=True)
    d = env.reset()
    assert d["obs"].shape[-1] == 16 + 4 * (N - 1)
    assert d["agent_features"].shape[-1] == 7      # x untouched by obs_other_agents


def test_the_default_path_still_sorts_by_distance():
    """Guard the historical behaviour the new flag replaces."""
    env = build(package_mass=MASSES, package_stiction_crew=CREWS)
    d = env.reset()
    assert d["obs"].shape[-1] == 16
    sc = env.scenario
    ap = sc.agent_pos()
    _, idx = sc._nearest_k(ap)
    pkg = sc.pkg_pos()
    dist = (ap[:, :, None, :] - pkg[:, None, :, :]).norm(dim=-1)
    taken = torch.gather(dist, 2, idx)
    assert bool((taken[..., 0] <= taken[..., 1] + 1e-6).all())


def test_obs_flags_tuple_matches_the_kwargs_the_scenario_accepts():
    sc = build(**PHYS).scenario
    for name in OBS_FLAGS:
        assert getattr(sc, name) is True


# ----------------------------------------------------------------- integration
@pytest.mark.parametrize("algo", ["full", "detached", "oracle", "uniform_s", "qmix"])
def test_the_whole_stack_trains_at_the_wider_x_and_obs(tmp_path, algo):
    """The graph net and the coalition mixer both size themselves from
    ``spec.x_dim``, so widening x must not need a single change in either. This
    runs a real rollout and a real learn step on the enriched config for every
    arm we intend to launch -- including qmix, which has no graph net at all.
    """
    import yaml
    from dc.train.config import load_config, spec_from_config
    from dc.train.loop import Trainer

    cfg = load_config("configs/base.yaml",
                      "configs/env/transport_coalition_v4_obs.yaml",
                      f"configs/algo/{algo}.yaml")
    spec = spec_from_config(cfg)
    assert (spec.obs_dim, spec.x_dim) == (60, 10)

    phys = dict((cfg.get("env") or {}).get("physics") or {})
    cfg.setdefault("env", {})["episode_limit"] = 8
    spec = spec.__class__(**{**{k: getattr(spec, k) for k in
                               ("n_agents", "n_packages", "obs_dim", "state_dim",
                                "x_dim", "n_actions")},
                             "episode_limit": 8, "k_slots_override": 5})
    env = TransportEnv(spec, num_envs=2, device="cpu", seed=0, **phys)
    trainer = Trainer(cfg, spec, env, eval_env=env, run_root=str(tmp_path))

    batch, _ = trainer.rollout(env, epsilon=1.0)
    assert batch["agent_features"].shape[-1] == 10
    assert batch["obs"].shape[-1] == 60

    before = [p.detach().clone() for p in trainer.mixer.parameters()]
    trainer.buffer.add_batch(batch)
    stats = trainer.learn(trainer.buffer.sample(2, device=trainer.device))
    assert stats["td_loss"] == stats["td_loss"]            # not NaN
    after = list(trainer.mixer.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after)), "mixer did not update"


def test_the_graph_net_actually_consumes_the_new_x_channels(tmp_path):
    """A sharper version of the above: perturb ONLY the crew channel of x and
    show S moves. If it does not, the membership network is still blind and
    3.38 bought nothing.
    """
    from dc.train.config import load_config, spec_from_config
    from dc.train.loop import Trainer

    cfg = load_config("configs/base.yaml",
                      "configs/env/transport_coalition_v4_obs.yaml",
                      "configs/algo/full.yaml")
    spec = spec_from_config(cfg)
    spec = spec.__class__(n_agents=spec.n_agents, n_packages=spec.n_packages,
                          obs_dim=spec.obs_dim, state_dim=spec.state_dim,
                          x_dim=spec.x_dim, n_actions=5, episode_limit=8,
                          k_slots_override=5)
    phys = dict((cfg.get("env") or {}).get("physics") or {})
    env = TransportEnv(spec, num_envs=2, device="cpu", seed=0, **phys)
    trainer = Trainer(cfg, spec, env, eval_env=env, run_root=str(tmp_path))
    batch, _ = trainer.rollout(env, epsilon=1.0)

    def membership(x):
        q, h = trainer.agent(batch["obs"])
        q_sel = q[:, :-1].gather(-1, batch["actions"]).squeeze(-1)
        _, S, _ = trainer.mixer(q_sel, h[:, :-1], x, batch["state"][:, :-1],
                                batch["positions"][:, :-1],
                                gt=batch["gt_coalitions"][:, :-1],
                                mask=batch["mask"], temperature=0.5)
        return S

    x = batch["agent_features"][:, :-1]
    base = membership(x)
    bumped = x.clone()
    bumped[..., 7] += 1.0                       # the crew channel only
    assert not torch.allclose(base, membership(bumped), atol=1e-6), \
        "S is unchanged by the crew channel -- the graph net is still blind to it"
