"""QMIX's monotone mixing network (Rashid et al., 2018).

Our primary flat baseline, and the operator VAST-spatial mixes its sub-team
values with (`dc.mixers.vast`). DynaCoalition replaces it with CoalitionMix,
which pools utilities per coalition first; keeping a faithful QMIX here is what
makes that comparison mean anything.

The mixer maps per-input utilities to a team value, conditioned on the global
state through a hypernetwork::

    hidden = ELU(values @ |W1(s)| + b1(s))
    Q_tot  = hidden @ |W2(s)| + V(s)

**Monotonicity.** Both weight matrices come from the hypernetwork passed
through ``abs``, and ELU is increasing, so ``dQ_tot/dvalues >= 0`` everywhere.
That is what preserves IGM: each agent's greedy action also maximises the team
value, so execution stays decentralised (Architecture.md Section 4). The biases
are *not* constrained -- only the weights have to be non-negative -- which is
what lets ``V(s)`` shift the team value freely with the state.

``n_agents`` is "number of inputs", not literally agents: the flat baseline
passes N agent utilities, while VAST-spatial passes K sub-team values.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from dc.contracts import ContractError

__all__ = ["QMixer"]


class QMixer(nn.Module):
    """Monotone hypernetwork mixer: ``(B, T, n_agents)`` + state -> ``(B, T, 1)``."""

    def __init__(
        self,
        n_agents: int,
        state_dim: int,
        *,
        mixing_embed_dim: int = 32,
        hypernet_embed: int = 64,
        hypernet_layers: int = 2,
    ) -> None:
        super().__init__()
        if n_agents <= 0 or state_dim <= 0:
            raise ContractError(f"n_agents and state_dim must be positive, got {n_agents}, {state_dim}")
        if hypernet_layers not in (1, 2):
            raise ContractError(f"hypernet_layers must be 1 or 2, got {hypernet_layers}")

        self.n_agents = int(n_agents)
        self.state_dim = int(state_dim)
        self.embed_dim = int(mixing_embed_dim)

        if hypernet_layers == 1:
            self.hyper_w1 = nn.Linear(state_dim, self.embed_dim * self.n_agents)
            self.hyper_w2 = nn.Linear(state_dim, self.embed_dim)
        else:
            self.hyper_w1 = nn.Sequential(
                nn.Linear(state_dim, hypernet_embed),
                nn.ReLU(),
                nn.Linear(hypernet_embed, self.embed_dim * self.n_agents),
            )
            self.hyper_w2 = nn.Sequential(
                nn.Linear(state_dim, hypernet_embed),
                nn.ReLU(),
                nn.Linear(hypernet_embed, self.embed_dim),
            )

        # Biases are unconstrained: monotonicity only needs non-negative weights.
        self.hyper_b1 = nn.Linear(state_dim, self.embed_dim)
        self.V = nn.Sequential(
            nn.Linear(state_dim, self.embed_dim), nn.ReLU(), nn.Linear(self.embed_dim, 1)
        )

    def forward(self, values: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """``values`` ``(B, T, n_agents)``, ``state`` ``(B, T, state_dim)`` -> ``(B, T, 1)``."""
        if values.dim() != 3 or values.shape[-1] != self.n_agents:
            raise ContractError(
                f"values must be (B, T, {self.n_agents}), got {tuple(values.shape)}"
            )
        if state.dim() != 3 or state.shape[-1] != self.state_dim:
            raise ContractError(
                f"state must be (B, T, {self.state_dim}), got {tuple(state.shape)}"
            )
        if values.shape[:2] != state.shape[:2]:
            raise ContractError(
                f"values and state disagree on (B, T): "
                f"{tuple(values.shape[:2])} vs {tuple(state.shape[:2])}"
            )

        b, t = values.shape[:2]
        v = values.reshape(b * t, 1, self.n_agents)
        s = state.reshape(b * t, self.state_dim)

        w1 = torch.abs(self.hyper_w1(s)).view(-1, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(s).view(-1, 1, self.embed_dim)
        hidden = F.elu(torch.bmm(v, w1) + b1)

        w2 = torch.abs(self.hyper_w2(s)).view(-1, self.embed_dim, 1)
        v_s = self.V(s).view(-1, 1, 1)
        q_tot = torch.bmm(hidden, w2) + v_s

        return q_tot.view(b, t, 1)
