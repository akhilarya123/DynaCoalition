"""DEPRECATED: use ``TransportEnv(agent_shaping_factor=w2)`` instead.

Akhil implemented this same potential inside the environment, where it belongs:
it is re-baselined at respawn alongside the package term and it supports
``shaping_gamma`` for exact policy invariance, which this wrapper does not.
``tests/test_shaping.py`` pins that his version and this one produce identical
rewards, and new configs should name his.

This module stays because the finished N=6 grid runs record
``target: dc.envs.shaping:make_shaped_transport`` in their ``config.yaml``, and
deleting it would make those results non-reproducible.

----

Potential-based shaping that rewards *positioning*, not just progress.

The problem this addresses (decisions/abhishek.md Sections 3.8-3.10): competent
play scores hugely, standing still scores zero, and approaching a package
without getting behind it first scores badly negative. Exploration only ever
produces the third, so the gradient points away from engaging at all.

The fix is to make "get on the correct side of a package" pay continuously,
*without* changing what the optimal policy is::

    Phi(s) = -w_package * sum_k dist(package_k, goal)
             -w_position * sum_i dist(agent_i, hit_pos_i)

``hit_pos_i`` is the point just behind agent *i*'s nearest package, opposite
the goal -- the same quantity VMAS's own dribble heuristic aims at. Every term
is a function of **state alone**, so the added reward is ``Phi(s') - Phi(s)``:
potential-based shaping, which Ng, Harada and Russell (1999) prove leaves the
optimal policy unchanged. Loops telescope to zero, so there is nothing to farm.

This is deliberately a **wrapper** rather than an edit to
``dc.envs.transport``: the environment is Akhil's file, the shaping is a pure
function of the state his env already returns, and keeping it separate means
either of us can drop it without touching the other's code.

Why not clip the existing shaping at zero instead, which was the obvious
alternative: ``max(0, Phi(s') - Phi(s))`` is not a potential difference, so the
guarantee dies and the agent can farm it -- push a package goalward (+), shove
it back (0 instead of -), push again (+). Our respawn makes that *attractive*,
since delivering teleports the package somewhere possibly far away.
"""

from __future__ import annotations

from typing import Any

import torch

from dc.contracts import EnvSpec

__all__ = ["PotentialShaping", "make_shaped_transport"]

PACKAGE_RADIUS = 0.15 / 2
AGENT_RADIUS = 0.03


class PotentialShaping:
    """Adds ``Phi(s') - Phi(s)`` to the reward of any transport-API environment.

    Pass-through for everything else, so the trainer cannot tell the difference.
    """

    def __init__(
        self,
        env: Any,
        *,
        w_position: float = 1.0,
        w_package: float = 0.0,
        hit_offset: float = PACKAGE_RADIUS + AGENT_RADIUS,
    ) -> None:
        self.env = env
        self.spec: EnvSpec = env.spec
        self.w_position = float(w_position)
        # 0 by default: the environment already shapes on package-to-goal
        # distance, and double-counting it would just rescale that term.
        self.w_package = float(w_package)
        self.hit_offset = float(hit_offset)
        self._phi: torch.Tensor | None = None

    # -- pass-through ----------------------------------------------------

    @property
    def num_envs(self) -> int:
        return self.env.num_envs

    @property
    def device(self):
        return self.env.device

    def __getattr__(self, item: str) -> Any:  # anything else the trainer asks for
        return getattr(self.__dict__["env"], item)

    # -- the potential ---------------------------------------------------

    def _parse(self, state: torch.Tensor):
        """State layout is ``[agent_pos, agent_vel, package_pos, package_vel, goal]``."""
        n, m, e = self.spec.n_agents, self.spec.n_packages, state.shape[0]
        agent_pos = state[:, : 2 * n].reshape(e, n, 2)
        pkg_pos = state[:, 4 * n : 4 * n + 2 * m].reshape(e, m, 2)
        goal = state[:, -2:]
        return agent_pos, pkg_pos, goal

    def potential(self, data: dict[str, torch.Tensor]) -> torch.Tensor:
        """``Phi(s)`` per environment, shape ``(E,)``. Higher is better."""
        agent_pos, pkg_pos, goal = self._parse(data["state"])

        to_goal = goal[:, None, :] - pkg_pos                       # (E, M, 2)
        direction = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        hit = pkg_pos - direction * self.hit_offset                # behind each package

        d_agent_hit = (agent_pos[:, :, None, :] - hit[:, None, :, :]).norm(dim=-1)  # (E,N,M)
        nearest = (agent_pos[:, :, None, :] - pkg_pos[:, None, :, :]).norm(dim=-1).argmin(-1)
        own_hit = d_agent_hit.gather(-1, nearest[..., None]).squeeze(-1)            # (E,N)

        phi = -self.w_position * own_hit.sum(-1)
        if self.w_package:
            phi = phi - self.w_package * (pkg_pos - goal[:, None, :]).norm(dim=-1).sum(-1)
        return phi

    # -- env API ---------------------------------------------------------

    def reset(self) -> dict[str, torch.Tensor]:
        data = self.env.reset()
        self._phi = self.potential(data)
        return data

    def step(self, actions: Any):
        data, reward, done, info = self.env.step(actions)
        phi = self.potential(data)
        delta = phi - self._phi

        # A delivered package respawns somewhere random, so hit_pos jumps and
        # the potential difference across that step is meaningless. Re-baseline
        # instead of paying it out, exactly as the env does for its own shaping.
        delivered = info.get("delivered_mask")
        if delivered is not None:
            delta = torch.where(delivered.any(dim=-1), torch.zeros_like(delta), delta)

        self._phi = phi
        return data, reward + delta[:, None], done, info


def make_shaped_transport(spec: EnvSpec, *, w_position: float = 1.0, w_package: float = 0.0,
                          **env_kwargs: Any) -> PotentialShaping:
    """Factory for configs: ``target: dc.envs.shaping:make_shaped_transport``."""
    from dc.envs.transport import TransportEnv

    return PotentialShaping(
        TransportEnv(spec, **env_kwargs), w_position=w_position, w_package=w_package
    )
