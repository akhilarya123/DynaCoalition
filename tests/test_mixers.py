"""Tests for the flat mixers: QMIX, VDN, and the coalition-mixer adapter.

The monotonicity tests are the important ones. If dQ_tot/dq_i can go negative,
IGM breaks and decentralised greedy execution is no longer justified
(Architecture.md Section 4), which would invalidate every method in the ladder,
not just this file.

The VAST-spatial tests live here too: they are what proves Akhil's
``build_vast_spatial`` works against the real ``QMixer`` rather than a
stand-in (akhil.md, question 9).
"""

from __future__ import annotations

import importlib.util

import pytest

from dc.contracts import ContractError, EnvSpec, resolve

needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="torch is not installed"
)
pytestmark = needs_torch

N12 = EnvSpec(n_agents=12, n_packages=4, obs_dim=16, state_dim=24, x_dim=7)
B, T = 3, 5


def _inputs(spec=N12, n_inputs=None, requires_grad=False):
    import torch

    n = spec.n_agents if n_inputs is None else n_inputs
    values = torch.randn(B, T, n, requires_grad=requires_grad)
    state = torch.randn(B, T, spec.state_dim)
    return values, state


# -- QMIX --------------------------------------------------------------------


def test_qmix_maps_utilities_and_state_to_a_team_value():
    from dc.mixers.qmix import QMixer

    mixer = QMixer(n_agents=N12.n_agents, state_dim=N12.state_dim)
    values, state = _inputs()
    assert mixer(values, state).shape == (B, T, 1)


def test_qmix_is_monotone_in_every_utility():
    """dQ_tot/dq_i >= 0 for all i: the IGM guarantee."""
    import torch

    from dc.mixers.qmix import QMixer

    torch.manual_seed(0)
    mixer = QMixer(n_agents=N12.n_agents, state_dim=N12.state_dim)
    for _ in range(20):  # random parameters and inputs, not just the init
        with torch.no_grad():
            for param in mixer.parameters():
                param.normal_(0.0, 0.5)
        values, state = _inputs(requires_grad=True)
        grad = torch.autograd.grad(mixer(values, state).sum(), values)[0]
        assert grad.min() >= 0.0, f"negative gradient {float(grad.min()):.3e} breaks IGM"


def test_qmix_raising_one_utility_never_lowers_the_team_value():
    """The same property end to end, without autograd."""
    import torch

    from dc.mixers.qmix import QMixer

    torch.manual_seed(1)
    mixer = QMixer(n_agents=N12.n_agents, state_dim=N12.state_dim)
    values, state = _inputs()
    base = mixer(values, state)
    for i in range(N12.n_agents):
        bumped = values.clone()
        bumped[..., i] += 1.5
        assert (mixer(bumped, state) - base).min() >= -1e-6


def test_qmix_actually_uses_the_state():
    import torch

    from dc.mixers.qmix import QMixer

    torch.manual_seed(2)
    mixer = QMixer(n_agents=N12.n_agents, state_dim=N12.state_dim)
    values, state = _inputs()
    assert not torch.allclose(mixer(values, state), mixer(values, torch.randn_like(state)))


def test_qmix_bias_is_unconstrained_so_q_tot_can_be_negative():
    """Only the weights are non-negative; V(s) must be free to shift Q_tot."""
    import torch

    from dc.mixers.qmix import QMixer

    torch.manual_seed(3)
    mixer = QMixer(n_agents=N12.n_agents, state_dim=N12.state_dim)
    values, state = _inputs()
    with torch.no_grad():  # push V(s) down
        mixer.V[-1].bias.fill_(-50.0)
        assert float(mixer(values, state).max()) < 0.0


@pytest.mark.parametrize("layers", [1, 2])
def test_qmix_supports_both_hypernet_depths(layers):
    from dc.mixers.qmix import QMixer

    mixer = QMixer(n_agents=6, state_dim=N12.state_dim, hypernet_layers=layers)
    values, state = _inputs(n_inputs=6)
    assert mixer(values, state).shape == (B, T, 1)


def test_qmix_rejects_mismatched_shapes():
    from dc.mixers.qmix import QMixer

    mixer = QMixer(n_agents=N12.n_agents, state_dim=N12.state_dim)
    values, state = _inputs()
    with pytest.raises(ContractError, match="values must be"):
        mixer(values[..., :-1], state)
    with pytest.raises(ContractError, match="state must be"):
        mixer(values, state[..., :-1])
    with pytest.raises(ContractError, match="disagree on"):
        mixer(values, state[:, :-1])


# -- VDN ---------------------------------------------------------------------


def test_vdn_is_the_plain_sum_and_ignores_the_state():
    import torch

    from dc.mixers.vdn import VDNMixer

    mixer = VDNMixer(n_agents=N12.n_agents, state_dim=N12.state_dim)
    values, state = _inputs()
    assert torch.allclose(mixer(values, state), values.sum(-1, keepdim=True))
    assert torch.allclose(mixer(values, state), mixer(values, None))
    assert sum(p.numel() for p in mixer.parameters()) == 0


# -- the adapter -------------------------------------------------------------


def test_flat_wrapper_answers_the_coalition_mixer_call():
    from dc.mixers.flat import build_flat

    mixer = build_flat(N12, base="dc.mixers.qmix:QMixer")
    values, state = _inputs()
    q_tot, S, aux = mixer(values, None, None, state, None, detach=True, temperature=0.3)
    assert q_tot.shape == (B, T, 1)
    assert S is None, "a flat mixer has no memberships; the loop writes -1 assignments"
    assert set(aux) == {"W", "m", "z"}


def test_flat_wrapper_builds_over_all_agents():
    from dc.mixers.flat import build_flat

    assert build_flat(N12, base="dc.mixers.qmix:QMixer").mixer.n_agents == N12.n_agents


@pytest.mark.parametrize("cfg", ["qmix", "vdn"])
def test_the_algo_configs_resolve_and_build(cfg):
    import yaml

    spec = yaml.safe_load(open(f"configs/algo/{cfg}.yaml"))["mixer"]
    mixer = resolve(spec["target"])(N12, **spec["args"])
    values, state = _inputs()
    q_tot, S, _ = mixer(values, None, None, state, None)
    assert q_tot.shape == (B, T, 1) and S is None


# -- VAST-spatial against the real QMixer (akhil.md question 9) --------------


def test_vast_spatial_builds_with_the_real_qmixer():
    """This is the unblocking test: his assumed constructor is the real one."""
    from dc.mixers.vast import VASTSpatial

    vast = VASTSpatial.build(N12)
    assert vast.mixer.n_agents == N12.k_slots, "VAST mixes over K sub-teams, not N agents"
    assert vast.mixer.state_dim == N12.state_dim


def test_vast_spatial_runs_end_to_end_and_stays_monotone():
    import torch

    from dc.mixers.vast import VASTSpatial

    torch.manual_seed(4)
    vast = VASTSpatial.build(N12)
    q_sel = torch.randn(B, T, N12.n_agents, requires_grad=True)
    state = torch.randn(B, T, N12.state_dim)
    positions = torch.rand(B, T, N12.n_agents, 2) * 2 - 1

    q_tot, S, aux = vast(q_sel, None, None, state, positions, gt=None, mask=None)
    assert q_tot.shape == (B, T, 1)
    assert S.shape == (B, T, N12.n_agents, N12.n_slots)
    assert torch.allclose(S.sum(-1), torch.ones(B, T, N12.n_agents))

    grad = torch.autograd.grad(q_tot.sum(), q_sel)[0]
    assert grad.min() >= 0.0, "VAST must stay monotone in each agent's utility"


def test_vast_config_resolves_and_builds():
    import yaml

    spec = yaml.safe_load(open("configs/algo/vast_spatial.yaml"))["mixer"]
    vast = resolve(spec["target"])(N12, **spec["args"])
    assert vast.mixer.n_agents == N12.k_slots
