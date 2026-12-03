"""The per-agent recurrent network: observations in, utilities out.

This is the only module that runs at execution time. Everything else -- the
mixer, the graph net, the structure losses -- exists to train it and is thrown
away afterwards (Architecture.md Section 1).

Shape: ``Linear -> ReLU -> GRUCell -> Linear``, the standard QMIX/VDN agent.
The GRU is what gives each agent memory of its own history, which matters here
because the observation shows only the two nearest packages, so an agent cannot
see the whole task state at any one step.

**Parameter sharing.** One network serves every agent, as in QMIX, VDN and
VAST. Agents are told apart by their observation and, when ``use_agent_id`` is
on, by a one-hot id appended to it. The id is concatenated *inside* this module
so ``spec.obs_dim`` keeps meaning "what the environment emits" and the batch
contract does not move.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from dc.contracts import ContractError, EnvSpec

__all__ = ["RNNAgent"]


class RNNAgent(nn.Module):
    def __init__(self, spec: EnvSpec, *, hidden_dim: int = 64, use_agent_id: bool = True) -> None:
        super().__init__()
        self.spec = spec
        self.hidden_dim = int(hidden_dim)
        self.use_agent_id = bool(use_agent_id)

        in_dim = spec.obs_dim + (spec.n_agents if self.use_agent_id else 0)
        self.fc1 = nn.Linear(in_dim, self.hidden_dim)
        self.rnn = nn.GRUCell(self.hidden_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, spec.n_actions)

    # -- helpers ---------------------------------------------------------

    def init_hidden(self, batch_size: int, device: torch.device | str = "cpu") -> torch.Tensor:
        """Zeroed hidden state ``(batch, N, hidden)``.

        Call this at the start of every episode, for the online *and* the
        target network (Architecture.md Section 11).
        """
        return torch.zeros(batch_size, self.spec.n_agents, self.hidden_dim, device=device)

    def _with_agent_id(self, obs: torch.Tensor) -> torch.Tensor:
        if not self.use_agent_id:
            return obs
        eye = torch.eye(self.spec.n_agents, device=obs.device, dtype=obs.dtype)
        return torch.cat([obs, eye.expand(*obs.shape[:-2], -1, -1)], dim=-1)

    # -- forward ---------------------------------------------------------

    def step(self, obs: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One timestep. ``obs`` ``(B, N, obs_dim)``, ``h`` ``(B, N, hidden)``.

        Returns utilities ``(B, N, n_actions)`` and the next hidden state.
        Used by the collector, which has to act one step at a time.
        """
        if obs.shape[-1] != self.spec.obs_dim:
            raise ContractError(f"obs must end in obs_dim={self.spec.obs_dim}, got {tuple(obs.shape)}")
        b, n = obs.shape[0], obs.shape[1]
        x = F.relu(self.fc1(self._with_agent_id(obs))).reshape(b * n, self.hidden_dim)
        h_next = self.rnn(x, h.reshape(b * n, self.hidden_dim)).view(b, n, self.hidden_dim)
        return self.fc2(h_next), h_next

    def forward(
        self, obs: torch.Tensor, h0: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Unroll a whole sequence from t = 0.

        ``obs`` is ``(B, T+1, N, obs_dim)``. Returns utilities
        ``(B, T+1, N, n_actions)`` and hidden states ``(B, T+1, N, hidden)``.

        The hidden state starts at zero for every sampled sequence, so replayed
        episodes are always unrolled from their own beginning -- never from a
        hidden state left over from another episode.
        """
        if obs.dim() != 4:
            raise ContractError(f"obs must be (B, T+1, N, obs_dim), got {tuple(obs.shape)}")
        b, t1 = obs.shape[0], obs.shape[1]
        h = self.init_hidden(b, obs.device) if h0 is None else h0

        qs, hs = [], []
        for t in range(t1):
            q, h = self.step(obs[:, t], h)
            qs.append(q)
            hs.append(h)
        return torch.stack(qs, dim=1), torch.stack(hs, dim=1)
