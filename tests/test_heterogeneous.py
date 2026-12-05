"""Per-package mass and per-agent strength (gated on torch + vmas).

Identical packages and identical agents make every balanced split equivalent by
symmetry, so a membership matrix can only ever encode group SIZES. These two
knobs break that; see decisions/abhishek.md 3.20.
"""

from __future__ import annotations

import pytest

pytest.importorskip("torch")
pytest.importorskip("vmas")

from dc.contracts import ContractError, EnvSpec  # noqa: E402
from dc.envs.transport import TransportEnv, state_dim_for  # noqa: E402


def spec(n=6, m=4):
    return EnvSpec(n_agents=n, n_packages=m, obs_dim=16, state_dim=state_dim_for(n, m),
                   x_dim=7, n_actions=5, episode_limit=50, k_slots_override=m + 1)


def build(**phys):
    return TransportEnv(spec(), num_envs=2, device="cpu", seed=0, **phys)


def test_a_scalar_mass_still_gives_every_package_that_mass():
    sc = build(package_mass=3.0).scenario
    assert sc.package_mass == 3.0, "the scalar attribute must survive for existing callers"
    assert sc.package_masses == [3.0] * 4
    assert [float(p.mass) for p in sc.packages] == [3.0] * 4


def test_a_per_package_sequence_reaches_the_landmarks():
    sc = build(package_mass=[2.0, 3.0, 4.0, 5.0]).scenario
    assert sc.package_masses == [2.0, 3.0, 4.0, 5.0]
    assert [float(p.mass) for p in sc.packages] == [2.0, 3.0, 4.0, 5.0]


def test_a_scalar_strength_still_gives_every_agent_that_strength():
    sc = build(agent_u_multiplier=2.0).scenario
    assert sc.agent_strengths == [2.0] * 6
    assert [float(a.u_multiplier) for a in sc.world.agents] == [2.0] * 6


def test_a_per_agent_sequence_reaches_the_agents():
    sc = build(agent_u_multiplier=[1.0, 1.0, 1.0, 3.0, 3.0, 3.0]).scenario
    assert sc.agent_strengths == [1.0, 1.0, 1.0, 3.0, 3.0, 3.0]
    assert [float(a.u_multiplier) for a in sc.world.agents] == [1.0, 1.0, 1.0, 3.0, 3.0, 3.0]


@pytest.mark.parametrize("bad,msg", [
    ([2.0, 3.0], "one per package"),
    ([2.0, 3.0, 4.0, 5.0, 6.0], "one per package"),
])
def test_a_wrong_length_mass_list_is_refused(bad, msg):
    with pytest.raises(ContractError, match=msg):
        build(package_mass=bad)


def test_a_wrong_length_strength_list_is_refused():
    with pytest.raises(ContractError, match="one per agent"):
        build(agent_u_multiplier=[1.0, 2.0])


@pytest.mark.parametrize("bad", [[2.0, 0.0, 4.0, 5.0], [2.0, -1.0, 4.0, 5.0]])
def test_non_positive_masses_are_refused(bad):
    with pytest.raises(ContractError, match="positive"):
        build(package_mass=bad)


def test_non_positive_strengths_are_refused():
    with pytest.raises(ContractError, match="positive"):
        build(agent_u_multiplier=[1.0, 1.0, 1.0, 1.0, 1.0, 0.0])


def test_a_heavier_package_moves_less_under_the_same_push():
    """The knob has to bite in the simulation, not just on the Landmark object."""
    import torch

    env = build(package_mass=[2.0, 8.0, 2.0, 8.0], package_friction=0.93,
                agent_u_multiplier=4.0)
    env.reset()
    sc = env.scenario
    e = 2
    # park every agent just left of package 0 and package 1, three each, and push right
    for i, a in enumerate(sc.world.agents):
        tgt = 0 if i < 3 else 1
        pos = torch.tensor([[-0.3 + 0.06 * (i % 3), 0.0 if tgt == 0 else 0.5]] * e)
        a.state.pos[:] = pos
        a.state.vel[:] = 0.0
    for k, p in enumerate(sc.packages):
        p.state.pos[:] = torch.tensor([[0.0, 0.0 if k == 0 else 0.5 if k == 1 else 2.0]] * e)
        p.state.vel[:] = 0.0
    start = [p.state.pos.clone() for p in sc.packages]
    right = torch.full((e, 6), 4, dtype=torch.long)  # action 4 = +x
    for _ in range(15):
        env.step(right)
    light = float((sc.packages[0].state.pos - start[0])[:, 0].mean())
    heavy = float((sc.packages[1].state.pos - start[1])[:, 0].mean())
    assert light > heavy, f"the 2.0 package should outrun the 8.0 one, got {light} vs {heavy}"
