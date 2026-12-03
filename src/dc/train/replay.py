"""Replay buffer of whole episodes.

Episodes, not transitions: the agent is recurrent, so a learner step has to
unroll a GRU from the start of an episode. Storing single transitions would
leave no way to reconstruct the hidden state the agent actually had.

Everything is kept on CPU and moved to the training device per sample, because
the buffer is far larger than anything we want resident on a laptop GPU. One
episode at N=12 is roughly 400 KB, so the default 1000-episode buffer is about
0.4 GB; at N=24 it is about twice that. ``memory_estimate_mb`` prints the number
for a given config, since getting this wrong shows up as an OOM 20 minutes into
a run rather than at startup.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import torch

from dc.contracts import BATCH_KEYS, ContractError, EnvSpec, validate_batch

__all__ = ["EpisodeReplay", "memory_estimate_mb"]


def memory_estimate_mb(spec: EnvSpec, capacity: int, horizon: int | None = None) -> float:
    """Rough resident size of a full buffer, in MB."""
    t = horizon or spec.episode_limit
    t1 = t + 1
    per_episode_floats = (
        t1 * spec.n_agents * spec.obs_dim          # obs
        + t1 * spec.state_dim                      # state
        + t1 * spec.n_agents * 2                   # positions
        + t1 * spec.n_agents * spec.x_dim          # agent_features
        + t1 * spec.n_agents * spec.n_actions      # avail_actions
        + t * 3                                    # rewards, dones, mask
    )
    per_episode_ints = t * spec.n_agents + t1 * spec.n_agents  # actions, gt
    return capacity * (per_episode_floats * 4 + per_episode_ints * 8) / 1e6


class EpisodeReplay:
    """Fixed-capacity ring buffer over contract-shaped episodes."""

    def __init__(self, spec: EnvSpec, capacity: int = 1000, *, seed: int = 0) -> None:
        if capacity <= 0:
            raise ContractError(f"capacity must be positive, got {capacity}")
        self.spec = spec
        self.capacity = int(capacity)
        self._episodes: list[dict[str, torch.Tensor]] = []
        self._next = 0
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self._episodes)

    @property
    def is_full(self) -> bool:
        return len(self._episodes) >= self.capacity

    # -- writing ---------------------------------------------------------

    def add_batch(self, batch: dict[str, Any]) -> int:
        """Split a collected ``(E, …)`` batch into E episodes and store them.

        The batch is validated once here. That makes the buffer the single
        place where a malformed rollout is caught, instead of it surfacing as a
        shape error deep inside the learner.
        """
        validate_batch(batch, self.spec)
        e = int(batch["mask"].shape[0])
        for i in range(e):
            episode = {k: batch[k][i].detach().to("cpu") for k in BATCH_KEYS}
            if self.is_full:
                self._episodes[self._next] = episode
                self._next = (self._next + 1) % self.capacity
            else:
                self._episodes.append(episode)
        return e

    # -- reading ---------------------------------------------------------

    def sample(self, n_episodes: int, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        """Uniformly sample ``n_episodes`` whole episodes, stacked into a batch."""
        if n_episodes > len(self._episodes):
            raise ContractError(
                f"asked for {n_episodes} episodes but the buffer holds {len(self._episodes)}"
            )
        idx = self._rng.choice(len(self._episodes), size=n_episodes, replace=False)
        return self._stack([self._episodes[int(i)] for i in idx], device)

    def _stack(
        self, episodes: Iterable[dict[str, torch.Tensor]], device: torch.device | str
    ) -> dict[str, torch.Tensor]:
        episodes = list(episodes)
        return {
            k: torch.stack([ep[k] for ep in episodes], dim=0).to(device) for k in BATCH_KEYS
        }
