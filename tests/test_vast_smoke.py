"""VAST-spatial with the real QMixer learns on fake-env batches (Set 4 "done when").

``tests/test_mixers.py`` already checks shapes and monotonicity; this checks the
other half: gradients reach both the agent and the mixer through the hard
sub-team pooling, and the loss actually goes down. Gated on torch.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from dc.contracts import EnvSpec  # noqa: E402
from dc.envs.fake import FakeTransportEnv  # noqa: E402
from dc.mixers.vast import VASTSpatial, build_vast_spatial  # noqa: E402

SPEC = EnvSpec(n_agents=12, n_packages=4, obs_dim=16, state_dim=24, x_dim=7)


@pytest.mark.parametrize("assignment", ["grid", "kmeans"])
def test_vast_spatial_trains_on_the_fake_env(assignment):
    torch.manual_seed(0)
    batch = FakeTransportEnv(SPEC, seed=0).sample_batch(8, 12, backend="torch", ragged=False)
    obs, x = batch["obs"][:, :-1], batch["agent_features"][:, :-1]
    s, p = batch["state"][:, :-1], batch["positions"][:, :-1]
    actions, target = batch["actions"], batch["rewards"]  # (B,T,N,1), (B,T,1)

    agent = torch.nn.Linear(SPEC.obs_dim, SPEC.n_actions)
    vast = build_vast_spatial(SPEC, assignment=assignment)  # real QMixer over K sub-team values
    assert isinstance(vast, VASTSpatial) and vast.mixer.n_agents == SPEC.k_slots
    opt = torch.optim.Adam([*agent.parameters(), *vast.parameters()], lr=5e-3)

    def loss():
        q_sel = agent(obs).gather(-1, actions).squeeze(-1)  # (B,T,N)
        q_tot, S, _ = vast(q_sel, None, x, s, p)
        assert q_tot.shape == (8, 12, 1) and S.shape == (8, 12, 12, SPEC.n_slots)
        return ((q_tot - target) ** 2).mean()

    first = float(loss().detach())
    for _ in range(150):
        opt.zero_grad()
        l = loss()
        l.backward()
        opt.step()
    last = float(loss().detach())

    assert last < 0.8 * first, f"loss did not fall: {first:.4f} -> {last:.4f}"
    assert agent.weight.grad.abs().sum() > 0  # credit reached the agent through the pooling
    assert vast.mixer.hyper_w1[-1].weight.grad.abs().sum() > 0  # and the QMIX hypernetwork
