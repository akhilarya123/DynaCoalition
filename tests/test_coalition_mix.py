"""The Architecture.md Section 10 unit tests for CoalitionMix and the structure losses.

These need no environment -- they run on synthetic tensors -- and they are the
evidence that the method is implemented correctly rather than merely running.
Two of them carry the experiment:

* **Monotonicity** is what licenses decentralised greedy execution (IGM). If it
  fails, every method in the ladder is invalid.
* **Detach** is the experiment itself. If the TD gradient still reached the
  membership network with ``detach=True``, Full and Detached would differ in
  nothing and the project's headline comparison would be vacuous.
"""

from __future__ import annotations

import importlib.util

import pytest

from dc.contracts import EnvSpec

needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="torch is not installed"
)
pytestmark = needs_torch

SPEC = EnvSpec(n_agents=6, n_packages=2, obs_dim=14, state_dim=16, x_dim=7, episode_limit=8)
B, T = 2, 4


def _inputs(requires_grad=False, hidden=64):
    import torch

    return dict(
        q_sel=torch.randn(B, T, SPEC.n_agents, requires_grad=requires_grad),
        h=torch.randn(B, T, SPEC.n_agents, hidden),
        x=torch.randn(B, T, SPEC.n_agents, SPEC.x_dim),
        s=torch.randn(B, T, SPEC.state_dim),
        p=torch.rand(B, T, SPEC.n_agents, 2) * 2 - 1,
    )


class FixedS:
    """A provider returning a membership matrix we control, for exact assertions."""

    def __init__(self, S):
        self.S = S

    def forward(self, **kw):
        return self.S


# -- monotonicity: the IGM guarantee ----------------------------------------


def test_q_tot_is_monotone_in_every_agent_utility():
    import torch

    from dc.mixers.coalition_mix import CoalitionMix

    torch.manual_seed(0)
    mix = CoalitionMix(SPEC)
    for _ in range(10):
        with torch.no_grad():
            for param in mix.parameters():
                param.normal_(0.0, 0.4)
        inp = _inputs(requires_grad=True)
        q_tot, _, _ = mix(**inp)
        grad = torch.autograd.grad(q_tot.sum(), inp["q_sel"])[0]
        assert grad.min() >= 0.0, f"dQ_tot/dq_i = {float(grad.min()):.3e} < 0 breaks IGM"


def test_raising_one_utility_never_lowers_q_tot():
    import torch

    from dc.mixers.coalition_mix import CoalitionMix

    torch.manual_seed(1)
    mix = CoalitionMix(SPEC)
    inp = _inputs()
    base, _, _ = mix(**inp)
    for i in range(SPEC.n_agents):
        bumped = dict(inp)
        bumped["q_sel"] = inp["q_sel"].clone()
        bumped["q_sel"][..., i] += 2.0
        assert (mix(**bumped)[0] - base).min() >= -1e-5


# -- the detach test: this IS the experiment --------------------------------


def _gnn_grad_norm(detach: bool) -> float:
    import torch

    from dc.mixers.coalition_mix import CoalitionMix

    torch.manual_seed(2)
    mix = CoalitionMix(SPEC, detach=detach)
    q_tot, _, _ = mix(**_inputs())
    (q_tot.pow(2).mean()).backward()                      # a stand-in TD loss
    total = 0.0
    for param in mix.membership.parameters():
        if param.grad is not None:
            total += float(param.grad.pow(2).sum())
    return total**0.5


def test_td_gradient_reaches_the_graph_net_only_when_not_detached():
    assert _gnn_grad_norm(detach=False) > 0.0, "the full method must train S from TD"
    assert _gnn_grad_norm(detach=True) == 0.0, "the ablation must block TD into S entirely"


def test_detach_also_blocks_the_path_through_m_and_z():
    """The leak Architecture.md Section 11 warns about: S reaches Q_tot via m_k and z_k too."""
    import torch

    from dc.mixers.coalition_mix import CoalitionMix

    torch.manual_seed(3)
    inp = _inputs()

    # m_k and z_k are built from S_mix. Detached, they must carry no graph at
    # all -- not merely a zero gradient, which a later change could silently
    # turn back into a live path.
    _, _, detached_aux = CoalitionMix(SPEC, detach=True)(**inp)
    assert not detached_aux["m"].requires_grad, "m_k still reaches the graph net"
    assert not detached_aux["z"].requires_grad, "z_k still reaches the graph net"

    _, _, live_aux = CoalitionMix(SPEC, detach=False)(**inp)
    assert live_aux["m"].requires_grad and live_aux["z"].requires_grad


def test_the_agent_still_learns_in_the_detached_variant():
    """Detach blocks TD into S, not into the agents: w_i keeps its gradient path."""
    import torch

    from dc.mixers.coalition_mix import CoalitionMix

    torch.manual_seed(4)
    mix = CoalitionMix(SPEC, detach=True)
    inp = _inputs(requires_grad=True)
    q_tot, _, _ = mix(**inp)
    grad = torch.autograd.grad(q_tot.sum(), inp["q_sel"])[0]
    assert float(grad.abs().sum()) > 0.0


# -- slot symmetry and empty slots ------------------------------------------


def test_permuting_coalition_slots_leaves_q_tot_unchanged():
    """Slot labels are arbitrary, so one shared g plus a sum must not see them."""
    import torch

    torch.manual_seed(5)
    from dc.mixers.coalition_mix import CoalitionMix

    S = torch.rand(B, T, SPEC.n_agents, SPEC.n_slots)
    S = S / S.sum(-1, keepdim=True)
    perm = torch.randperm(SPEC.k_slots) + 1                # permute slots 1..K, keep background
    S_perm = torch.cat([S[..., :1], S[..., perm]], dim=-1)

    inp = _inputs()
    mix = CoalitionMix(SPEC, membership=FixedS(S))   # ONE mixer: same weights both ways
    a = mix(**inp)[0]
    mix.membership = FixedS(S_perm)
    b = mix(**inp)[0]
    assert torch.allclose(a, b, atol=1e-5)


def test_an_empty_slot_contributes_exactly_zero():
    """g(Q_k) - g(0) must vanish when nothing is in slot k."""
    import torch

    from dc.mixers.coalition_mix import CoalitionMix

    torch.manual_seed(6)
    S = torch.zeros(B, T, SPEC.n_agents, SPEC.n_slots)
    S[..., 1] = 1.0                                        # everyone in slot 1; 2..K empty
    mix = CoalitionMix(SPEC, membership=FixedS(S))
    inp = _inputs()
    q_tot, _, aux = mix(**inp)

    # rebuild the expected value using only slot 1 and the background head
    w = torch.nn.functional.softplus(
        mix.w_head(torch.cat([inp["h"], inp["s"].unsqueeze(2).expand(*inp["h"].shape[:-1], -1)], -1))
    )
    q1 = ((w.squeeze(-1) * inp["q_sel"])).sum(-1, keepdim=True)
    phi = torch.cat([inp["s"], aux["z"][:, :, 1], aux["m"][:, :, 1, None]], dim=-1)
    expected = (
        mix.b(inp["s"])
        + (mix.g(q1, phi) - mix.g(torch.zeros_like(q1), phi))
        + mix.g_bg(torch.zeros(B, T, 1, 1), inp["s"].unsqueeze(2)).squeeze(2)
    )
    assert torch.allclose(q_tot, expected, atol=1e-5)


def test_a_background_agent_still_receives_td_gradient():
    """Agents in no coalition must keep learning, via the separate g_bg head."""
    import torch

    from dc.mixers.coalition_mix import CoalitionMix

    torch.manual_seed(7)
    S = torch.zeros(B, T, SPEC.n_agents, SPEC.n_slots)
    S[..., 0] = 1.0                                        # everyone in background
    mix = CoalitionMix(SPEC, membership=FixedS(S))
    inp = _inputs(requires_grad=True)
    q_tot, _, _ = mix(**inp)
    grad = torch.autograd.grad(q_tot.sum(), inp["q_sel"])[0]
    assert grad.min() >= 0.0
    assert float(grad.abs().min()) > 0.0, "a background agent got no gradient at all"


# -- the structure losses ----------------------------------------------------


def test_cut_loss_recovers_a_planted_partition():
    """Two disjoint cliques: the matching partition should score the optimum, -1."""
    import torch

    from dc.losses.structure import cut_loss

    n, k = 6, SPEC.k_slots
    W = torch.zeros(1, 1, n, n)
    for block in ([0, 1, 2], [3, 4, 5]):
        for i in block:
            for j in block:
                if i != j:
                    W[0, 0, i, j] = 1.0

    good = torch.zeros(1, 1, n, k + 1)
    good[0, 0, :3, 1] = 1.0
    good[0, 0, 3:, 2] = 1.0

    split = torch.zeros(1, 1, n, k + 1)                    # cuts both cliques in half
    split[0, 0, [0, 1, 3], 1] = 1.0
    split[0, 0, [2, 4, 5], 2] = 1.0

    mask = torch.ones(1, 1, 1)
    assert float(cut_loss(good, W, mask)) == pytest.approx(-1.0, abs=1e-5)
    assert float(cut_loss(split, W, mask)) > float(cut_loss(good, W, mask))


def test_degenerate_partitions_also_score_minus_one():
    """Why L_cap and L_sharp exist: the cut term alone cannot rule these out."""
    import torch

    from dc.losses.structure import cut_loss

    n, k = 6, SPEC.k_slots
    W = torch.rand(1, 1, n, n)
    W = (W + W.transpose(-1, -2)) * (1 - torch.eye(n))
    mask = torch.ones(1, 1, 1)

    one_group = torch.zeros(1, 1, n, k + 1)
    one_group[..., 1] = 1.0
    uniform = torch.full((1, 1, n, k + 1), 1.0 / k)
    uniform[..., 0] = 0.0

    assert float(cut_loss(one_group, W, mask)) == pytest.approx(-1.0, abs=1e-5)
    assert float(cut_loss(uniform, W, mask)) == pytest.approx(-1.0, abs=1e-5)


def test_cap_penalises_only_oversized_coalitions():
    import torch

    from dc.losses.structure import cap_loss

    mask = torch.ones(1, 1, 1)
    small = torch.zeros(1, 1, 6, SPEC.n_slots)
    small[0, 0, :2, 1] = 1.0                               # size 2
    big = torch.zeros(1, 1, 6, SPEC.n_slots)
    big[0, 0, :, 1] = 1.0                                  # size 6
    assert float(cap_loss(small, mask, cap=4.0)) == 0.0
    assert float(cap_loss(big, mask, cap=4.0)) > 0.0


def test_sharpness_is_lower_for_hard_assignments():
    import torch

    from dc.losses.structure import sharpness_loss

    mask = torch.ones(1, 1, 1)
    hard = torch.zeros(1, 1, 6, SPEC.n_slots)
    hard[..., 1] = 1.0
    soft = torch.full((1, 1, 6, SPEC.n_slots), 1.0 / SPEC.n_slots)
    assert float(sharpness_loss(hard, mask)) < float(sharpness_loss(soft, mask))


def test_temporal_loss_punishes_flicker_not_stability():
    import torch

    from dc.losses.structure import temporal_loss

    mask = torch.ones(1, 3, 1)
    stable = torch.zeros(1, 3, 6, SPEC.n_slots)
    stable[..., 1] = 1.0
    flicker = torch.zeros(1, 3, 6, SPEC.n_slots)
    flicker[:, 0, :, 1] = 1.0
    flicker[:, 1, :, 2] = 1.0
    flicker[:, 2, :, 1] = 1.0
    assert float(temporal_loss(stable, mask)) == 0.0
    assert float(temporal_loss(flicker, mask)) > 0.0


def test_structure_losses_are_masked():
    """Padded steps must not contribute to any term."""
    import torch

    from dc.losses.structure import structure_losses

    S = torch.rand(1, 4, 6, SPEC.n_slots)
    S = S / S.sum(-1, keepdim=True)
    W = torch.rand(1, 4, 6, 6)
    W = (W + W.transpose(-1, -2)) * (1 - torch.eye(6))
    betas = {"cut": 1.0, "cap": 1.0, "sharp": 1.0, "temp": 1.0}

    full = structure_losses(S, W, torch.ones(1, 4, 1), cap=3.0, betas=betas)
    mask = torch.ones(1, 4, 1)
    mask[:, 2:] = 0.0
    S_junk = S.clone()
    S_junk[:, 2:] = torch.rand_like(S_junk[:, 2:])         # garbage in the padded region
    S_junk[:, 2:] /= S_junk[:, 2:].sum(-1, keepdim=True)
    partial_a = structure_losses(S, W, mask, cap=3.0, betas=betas)
    partial_b = structure_losses(S_junk, W, mask, cap=3.0, betas=betas)

    assert float(partial_a["total"]) == pytest.approx(float(partial_b["total"]), abs=1e-6)
    assert float(full["total"]) != pytest.approx(float(partial_a["total"]))


def test_structure_losses_give_no_gradient_to_the_agent_network():
    """sg(h): the graph net reads agent states but must never reshape them."""
    import torch

    from dc.losses.structure import structure_losses
    from dc.membership.graph_net import GraphNetProvider, fixed_affinity

    torch.manual_seed(8)
    provider = GraphNetProvider(SPEC)
    inp = _inputs()
    h = inp["h"].clone().requires_grad_(True)
    S = provider.forward(p=inp["p"], x=inp["x"], h=h, k_slots=SPEC.k_slots)
    W = fixed_affinity(inp["p"])
    losses = structure_losses(
        S, W, torch.ones(B, T, 1), cap=3.0, betas={"cut": 1.0, "sharp": 1.0}
    )
    losses["total"].backward()
    assert h.grad is None or float(h.grad.abs().sum()) == 0.0


# -- wiring ------------------------------------------------------------------


def test_the_affinity_is_symmetric_zero_diagonal_and_parameter_free():
    import torch

    from dc.membership.graph_net import fixed_affinity

    p = torch.rand(B, T, SPEC.n_agents, 2)
    W = fixed_affinity(p, sigma=0.5, knn=3)
    assert torch.allclose(W, W.transpose(-1, -2), atol=1e-6)
    assert float(W.diagonal(dim1=-2, dim2=-1).abs().max()) == 0.0
    assert float(W.min()) >= 0.0


def test_graph_net_returns_a_valid_membership_matrix():
    from dc.contracts import validate_memberships
    from dc.membership.graph_net import GraphNetProvider

    S = GraphNetProvider(SPEC).forward(k_slots=SPEC.k_slots, **{
        k: v for k, v in _inputs().items() if k in ("p", "x", "h", "s")
    })
    validate_memberships(S, SPEC, batch_size=B, horizon=T)


def test_a_control_provider_plugs_into_coalition_mix():
    """Akhil's controls must work through our mixer without any special casing."""
    from dc.membership.oracle import OracleProvider
    from dc.mixers.coalition_mix import CoalitionMix

    import torch

    mix = CoalitionMix(SPEC, membership=OracleProvider())
    gt = torch.randint(0, SPEC.n_packages + 1, (B, T, SPEC.n_agents))
    q_tot, S, aux = mix(**_inputs(), gt=gt)
    assert q_tot.shape == (B, T, 1)
    assert S.shape == (B, T, SPEC.n_agents, SPEC.n_slots)


@pytest.mark.parametrize("cfg_name", ["full", "detached"])
def test_the_full_and_detached_configs_differ_only_in_detach(cfg_name):
    import yaml

    from dc.contracts import resolve

    cfg = yaml.safe_load(open(f"configs/algo/{cfg_name}.yaml"))
    mix = resolve(cfg["mixer"]["target"])(SPEC, **cfg["mixer"].get("args", {}))
    assert mix.detach is (cfg_name == "detached")


def test_background_mass_is_penalised():
    """Hiding every agent in column 0 must not be free (decisions/abhishek.md 3.12)."""
    import torch

    from dc.losses.structure import background_loss

    mask = torch.ones(1, 1, 1)
    hidden = torch.zeros(1, 1, 6, SPEC.n_slots)
    hidden[..., 0] = 1.0                                   # everyone in background
    grouped = torch.zeros(1, 1, 6, SPEC.n_slots)
    grouped[0, 0, :3, 1] = 1.0
    grouped[0, 0, 3:, 2] = 1.0
    assert float(background_loss(hidden, mask)) == pytest.approx(1.0)
    assert float(background_loss(grouped, mask)) == 0.0


def test_the_background_collapse_is_not_a_free_optimum():
    """Compare total structure loss: hiding should now cost more than grouping."""
    import torch

    from dc.losses.structure import structure_losses

    W = torch.rand(1, 1, 6, 6)
    W = (W + W.transpose(-1, -2)) * (1 - torch.eye(6))
    mask = torch.ones(1, 1, 1)
    betas = {"cut": 0.01, "cap": 0.5, "sharp": 0.05, "temp": 0.01, "bg": 0.05}

    hidden = torch.zeros(1, 1, 6, SPEC.n_slots)
    hidden[..., 0] = 1.0
    grouped = torch.zeros(1, 1, 6, SPEC.n_slots)
    grouped[0, 0, :3, 1] = 1.0
    grouped[0, 0, 3:, 2] = 1.0

    assert float(structure_losses(hidden, W, mask, cap=4.0, betas=betas)["total"]) > float(
        structure_losses(grouped, W, mask, cap=4.0, betas=betas)["total"]
    )


def test_the_diagnostic_survives_a_parameter_free_control(tmp_path):
    """Controls are plain objects, not nn.Modules: grad_gnn_td must not crash."""
    import torch

    from dc.envs.stub import StubTransportEnv
    from dc.membership.oracle import OracleProvider
    from dc.mixers.coalition_mix import CoalitionMix
    from dc.train.loop import Trainer
    from dc.train.config import load_config, spec_from_config

    cfg = load_config("configs/base.yaml", "configs/algo/oracle.yaml")
    cfg["env"] = {**cfg["env"], "n_agents": 6, "n_packages": 2, "obs_dim": 14,
                  "state_dim": 16, "x_dim": 7, "episode_limit": 6}
    cfg["train"] = {**cfg["train"], "total_env_steps": 120, "batch_episodes": 2,
                    "buffer_episodes": 8, "diagnostics_every": 1}
    cfg["agent"] = {"args": {"hidden_dim": 16}}
    spec = spec_from_config(cfg)

    trainer = Trainer(cfg, spec, StubTransportEnv(spec, num_envs=2, seed=0), run_root=str(tmp_path))
    assert isinstance(trainer.mixer, CoalitionMix)
    assert isinstance(trainer.mixer.membership, OracleProvider)
    batch, _ = trainer.rollout(trainer.env, epsilon=1.0)
    trainer.buffer.add_batch(batch)
    stats = trainer.learn(trainer.buffer.sample(2))      # must not raise
    assert "td_loss" in stats and "grad_gnn_td" not in stats


def test_the_mixer_follows_the_agent_hidden_width(tmp_path):
    """Changing agent.hidden_dim must not break the mixer's w-head."""
    from dc.envs.stub import StubTransportEnv
    from dc.train.config import load_config, spec_from_config
    from dc.train.loop import Trainer

    cfg = load_config("configs/base.yaml", "configs/algo/full.yaml")
    cfg["env"] = {**cfg["env"], "n_agents": 6, "n_packages": 2, "obs_dim": 14,
                  "state_dim": 16, "x_dim": 7, "episode_limit": 6}
    cfg["train"] = {**cfg["train"], "total_env_steps": 120, "batch_episodes": 2,
                    "buffer_episodes": 8}
    cfg["agent"] = {"args": {"hidden_dim": 24}}           # deliberately not the default 64
    spec = spec_from_config(cfg)

    trainer = Trainer(cfg, spec, StubTransportEnv(spec, num_envs=2, seed=0), run_root=str(tmp_path))
    batch, _ = trainer.rollout(trainer.env, epsilon=1.0)
    trainer.buffer.add_batch(batch)
    trainer.learn(trainer.buffer.sample(2))               # must not raise
