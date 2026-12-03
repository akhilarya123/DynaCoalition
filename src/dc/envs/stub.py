"""A steppable stand-in for the real environment.

``fake.py`` generates whole batches; it cannot be stepped, so it cannot
exercise the collector. This is the other half of that idea: it answers the
same API as ``dc.envs.transport.TransportEnv`` (``reset`` / ``step``) with
contract-shaped tensors, so the training loop, replay buffer, evaluator and
record dumping can all be tested end to end without VMAS or torch-on-GPU.

**It is not a simulator.** The physics are a toy: agents move one cell per
action, a package is "delivered" when two agents are touching it, and the
reward is distance-based shaping. Nothing learned here says anything about the
real task -- it exists so a shape error or an off-by-one in the loop shows up
in a two-second test instead of twenty minutes into a VMAS run.

It draws from its **own** ``torch.Generator`` rather than the global RNG, so
env randomness is independent of whatever the networks consume. That is the
property paired Full-vs-Detached runs need (decisions/abhishek.md Section 5.1).
"""

from __future__ import annotations

from typing import Any

import torch

from dc.contracts import ContractError, EnvSpec

__all__ = ["StubTransportEnv"]


class StubTransportEnv:
    def __init__(
        self,
        spec: EnvSpec,
        *,
        num_envs: int = 8,
        device: str | torch.device = "cpu",
        seed: int = 0,
        speed: float = 0.1,
        contact_radius: float = 0.25,
        world: float = 1.0,
    ) -> None:
        if spec.x_dim < 7:
            raise ContractError(f"stub emits 7 agent features, needs x_dim >= 7, got {spec.x_dim}")
        self.spec = spec
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.speed, self.contact_radius, self.world = float(speed), float(contact_radius), float(world)
        self.gen = torch.Generator(device="cpu").manual_seed(int(seed))
        self._t = 0
        # stay, up, down, left, right
        self._moves = torch.tensor(
            [[0.0, 0.0], [0.0, 1.0], [0.0, -1.0], [-1.0, 0.0], [1.0, 0.0]], device=self.device
        )

    # -- internals -------------------------------------------------------

    def _rand(self, *shape: int) -> torch.Tensor:
        return (torch.rand(*shape, generator=self.gen) * 2 - 1).to(self.device) * self.world

    def _dist(self) -> torch.Tensor:
        """Agent-to-package distances ``(E, N, M)``."""
        return (self.pos[:, :, None, :] - self.pkg[:, None, :, :]).norm(dim=-1)

    def _gt(self) -> torch.Tensor:
        d = self._dist()
        nearest = d.argmin(dim=-1)
        near_d = d.gather(-1, nearest[..., None]).squeeze(-1)
        return torch.where(near_d <= self.contact_radius, nearest + 1, 0).long()

    def _features(self) -> torch.Tensor:
        d = self._dist()
        nearest = d.argmin(dim=-1)
        offset = self.pkg.gather(1, nearest.reshape(self.num_envs, -1, 1).expand(-1, -1, 2)) - self.pos
        near_d = d.gather(-1, nearest[..., None])
        x = torch.cat([self.pos, self.vel, offset, near_d], dim=-1)  # package - agent, as in transport
        if x.shape[-1] < self.spec.x_dim:
            pad = torch.zeros(*x.shape[:-1], self.spec.x_dim - x.shape[-1], device=self.device)
            x = torch.cat([x, pad], dim=-1)
        return x[..., : self.spec.x_dim]

    def _data(self) -> dict[str, torch.Tensor]:
        e, n = self.num_envs, self.spec.n_agents
        x = self._features()
        obs = torch.cat([x, x], dim=-1)[..., : self.spec.obs_dim]
        if obs.shape[-1] < self.spec.obs_dim:
            obs = torch.cat(
                [obs, torch.zeros(e, n, self.spec.obs_dim - obs.shape[-1], device=self.device)], -1
            )
        flat = torch.cat([self.pos.reshape(e, -1), self.pkg.reshape(e, -1)], dim=-1)
        state = torch.zeros(e, self.spec.state_dim, device=self.device)
        state[:, : min(flat.shape[-1], self.spec.state_dim)] = flat[:, : self.spec.state_dim]
        return {
            "obs": obs,
            "state": state,
            "positions": self.pos.clone(),
            "agent_features": x,
            "avail_actions": torch.ones(e, n, self.spec.n_actions, device=self.device),
            "gt_coalitions": self._gt(),
        }

    # -- API -------------------------------------------------------------

    def reset(self) -> dict[str, torch.Tensor]:
        e, n, m = self.num_envs, self.spec.n_agents, self.spec.n_packages
        self.pos = self._rand(e, n, 2)
        self.vel = torch.zeros_like(self.pos)
        self.pkg = self._rand(e, m, 2)
        self.delivered = torch.zeros(e, device=self.device)
        self._prev_d = self._dist().min(dim=-1).values.mean(dim=-1)
        self._t = 0
        return self._data()

    def step(self, actions: Any):
        if self._t >= self.spec.episode_limit:
            raise RuntimeError("episode is over; call reset()")
        a = torch.as_tensor(actions, device=self.device).long()
        if a.shape != (self.num_envs, self.spec.n_agents):
            raise ValueError(f"actions must be {(self.num_envs, self.spec.n_agents)}, got {tuple(a.shape)}")

        self.vel = self._moves[a] * self.speed
        self.pos = (self.pos + self.vel).clamp(-self.world, self.world)
        self._t += 1

        # a package is delivered when at least two agents are touching it
        gt = self._gt()
        touching = torch.stack(
            [(gt == k + 1).sum(dim=-1) for k in range(self.spec.n_packages)], dim=-1
        )
        delivered = touching >= 2
        n_del = delivered.sum(dim=-1).float()
        if bool(delivered.any()):  # respawn delivered packages
            fresh = self._rand(self.num_envs, self.spec.n_packages, 2)
            self.pkg = torch.where(delivered[..., None], fresh, self.pkg)
        self.delivered = self.delivered + n_del

        d = self._dist().min(dim=-1).values.mean(dim=-1)
        reward = (self._prev_d - d) * 10.0 + n_del * 5.0
        self._prev_d = d

        done_flag = self._t >= self.spec.episode_limit
        done = torch.full((self.num_envs, 1), float(done_flag), device=self.device)
        info = {
            "delivered_now": n_del,
            "delivered_mask": delivered,  # (E, M), same as the real env
            "delivered_total": self.delivered.clone(),
            "truncated": done.clone(),  # time limit only, like the real env
        }
        return self._data(), reward[:, None], done, info
