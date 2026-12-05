"""Tests for the potential-based shaping wrapper.

The property that matters is the one the theory gives us: a loop in state
space must pay exactly zero. If that breaks, the optimal policy can move and
the agent may farm the shaping instead of doing the task.
"""

from __future__ import annotations

import importlib.util

import pytest

from dc.contracts import EnvSpec

needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None, reason="torch is not installed"
)
pytestmark = needs_torch

SPEC = EnvSpec(n_agents=4, n_packages=1, obs_dim=10, state_dim=22, x_dim=7, episode_limit=8)
# state = agent_pos(2N=8) + agent_vel(8) + pkg_pos(2) + pkg_vel(2) + goal(2) = 22


class ScriptedEnv:
    """Replays a fixed list of states, so the wrapper's arithmetic is checkable."""

    def __init__(self, states, delivered=None):
        import torch

        self.spec = SPEC
        self.num_envs = 1
        self.device = torch.device("cpu")
        self.states = states
        self.delivered = delivered or [False] * len(states)
        self.i = 0
        self._torch = torch

    def _data(self):
        return {"state": self.states[self.i]}

    def reset(self):
        self.i = 0
        return self._data()

    def step(self, actions):
        torch = self._torch
        self.i += 1
        info = {"delivered_mask": torch.tensor([[self.delivered[self.i]]])}
        return self._data(), torch.zeros(1, 1), torch.zeros(1, 1), info


def _state(agent_xy, pkg_xy=(0.0, 0.0), goal_xy=(1.0, 0.0)):
    import torch

    s = torch.zeros(1, SPEC.state_dim)
    for i in range(SPEC.n_agents):
        s[0, 2 * i : 2 * i + 2] = torch.tensor(agent_xy)
    s[0, 4 * SPEC.n_agents : 4 * SPEC.n_agents + 2] = torch.tensor(pkg_xy)
    s[0, -2:] = torch.tensor(goal_xy)
    return s


def test_moving_behind_the_package_is_rewarded():
    from dc.envs.shaping import PotentialShaping

    far = _state((-2.0, 0.0))     # well away from the package
    behind = _state((-0.2, 0.0))  # on the far side of the package from the goal
    env = PotentialShaping(ScriptedEnv([far, behind]), w_position=1.0)
    env.reset()
    _, reward, _, _ = env.step(None)
    assert float(reward) > 0.0, "approaching the pushing position should pay"


def test_a_round_trip_pays_exactly_zero():
    """The telescoping property: no farming a cycle."""
    import torch

    from dc.envs.shaping import PotentialShaping

    a, b = _state((-2.0, 0.0)), _state((-0.2, 0.0))
    env = PotentialShaping(ScriptedEnv([a, b, a]), w_position=1.0)
    env.reset()
    total = sum(float(env.step(None)[1]) for _ in range(2))
    assert total == pytest.approx(0.0, abs=1e-5)


def test_a_delivery_does_not_pay_out_the_respawn_jump():
    """A respawned package teleports, so that step's potential difference is meaningless."""
    from dc.envs.shaping import PotentialShaping

    near = _state((-0.2, 0.0), pkg_xy=(0.0, 0.0))
    after = _state((-0.2, 0.0), pkg_xy=(5.0, 5.0))  # package respawned far away
    env = PotentialShaping(ScriptedEnv([near, after], delivered=[False, True]), w_position=1.0)
    env.reset()
    _, reward, _, _ = env.step(None)
    assert float(reward) == pytest.approx(0.0, abs=1e-6)


def test_the_wrapper_is_transparent_to_the_trainer():
    from dc.envs.shaping import PotentialShaping

    env = PotentialShaping(ScriptedEnv([_state((0.0, 0.0)), _state((0.1, 0.0))]))
    assert env.num_envs == 1 and env.spec is SPEC
    data = env.reset()
    assert "state" in data


# -- equivalence with the in-env implementation that replaces this one -------


@pytest.mark.skipif(importlib.util.find_spec("vmas") is None, reason="vmas not installed")
def test_in_env_agent_shaping_matches_this_wrapper():
    """Akhil's TransportEnv(agent_shaping_factor=w) == this wrapper at w_position=w.

    This is what lets us switch new configs to the in-env version while the
    finished N=6 grid, which ran through the wrapper, stays comparable.
    """
    import torch

    from dc.envs.shaping import PotentialShaping
    from dc.envs.transport import TransportEnv
    from dc.train.config import load_config, spec_from_config

    cfg = load_config("configs/base.yaml", "configs/env/transport_fast.yaml")
    spec = spec_from_config(cfg)
    phys = {k: v for k, v in cfg["env"]["physics"].items() if k != "agent_shaping_factor"}

    in_env = TransportEnv(spec, num_envs=4, device="cpu", seed=0,
                          **{**phys, "agent_shaping_factor": 1.0})
    wrapped = PotentialShaping(
        TransportEnv(spec, num_envs=4, device="cpu", seed=0, **phys), w_position=1.0
    )
    in_env.reset()
    wrapped.reset()

    torch.manual_seed(0)
    worst = 0.0
    for _ in range(30):
        a = torch.randint(0, spec.n_actions, (4, spec.n_agents))
        _, r_env, _, _ = in_env.step(a)
        _, r_wrap, _, _ = wrapped.step(a)
        worst = max(worst, float((r_env - r_wrap).abs().max()))
    assert worst < 1e-4, f"implementations diverged by {worst:.2e}"
