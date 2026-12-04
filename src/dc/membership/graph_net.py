"""The learned membership network: the one component the experiment is about.

Every other provider in `dc.membership` is a fixed control. This one has
parameters, and whether the TD gradient is allowed to reach them is exactly the
Full vs Detached question (Architecture.md Section 6).

Two pieces:

* :func:`fixed_affinity` -- ``W_ij = M_ij * exp(-d_ij^2 / sigma^2)`` with a
  symmetric kNN mask and zero diagonal, recomputed every step from positions.
  **Parameter-free on purpose.** A learned affinity would get no gradient at
  all in the Detached ablation (TD cannot reach it and the cut loss uses W as a
  constant), so the ablation would run on random affinities and the comparison
  would be rigged (PROJECT_CONTEXT.md Section 5).
* :class:`GraphNetProvider` -- message passing over that graph, producing soft
  memberships ``S = softmax(GNN(W, sg(h), x) / T)``.

``sg(h)`` is a stop-gradient on the agent hidden states: the graph network may
*read* what agents have learned but never reshape it. Without it the structure
losses would train agent representations, adding a second difference between
the two variants and spoiling the controlled comparison.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from dc.contracts import EnvSpec

__all__ = ["fixed_affinity", "GraphNetProvider"]


def fixed_affinity(
    p: torch.Tensor, *, sigma: float = 0.5, knn: int = 6, eps: float = 1e-8
) -> torch.Tensor:
    """Distance-based affinity ``(B, T, N, N)`` from positions ``(B, T, N, 2)``.

    Symmetric, zero on the diagonal, and non-negative. Nothing here is learned.
    """
    d2 = torch.cdist(p, p).pow(2)                                  # (B, T, N, N)
    w = torch.exp(-d2 / (sigma**2 + eps))

    n = p.shape[-2]
    k = min(int(knn), n - 1)
    if k > 0 and k < n - 1:
        # keep each node's k nearest neighbours, then symmetrise (i~j if either kept the other)
        far = d2 + torch.eye(n, device=p.device).mul(1e9)          # never pick self
        idx = far.topk(k, dim=-1, largest=False).indices
        keep = torch.zeros_like(w).scatter_(-1, idx, 1.0)
        keep = torch.maximum(keep, keep.transpose(-1, -2))
        w = w * keep

    return w * (1.0 - torch.eye(n, device=p.device))


class GraphNetProvider(nn.Module):
    """Soft coalition memberships from the affinity graph, agent states and features.

    Returns ``S`` of shape ``(B, T, N, K+1)``; rows sum to 1; column 0 is the
    background slot. ``temperature`` is an attribute rather than an argument so
    the provider call stays identical for every control (akhil.md Section 6.1);
    :class:`dc.mixers.coalition_mix.CoalitionMix` sets it from the schedule.
    """

    def __init__(
        self,
        spec: EnvSpec,
        *,
        hidden_dim: int = 64,
        agent_hidden_dim: int = 64,
        rounds: int = 2,
        sigma: float = 0.5,
        knn: int = 6,
        temperature: float = 1.0,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.sigma, self.knn, self.rounds = float(sigma), int(knn), int(rounds)
        self.temperature = float(temperature)

        self.encode = nn.Linear(spec.x_dim + agent_hidden_dim, hidden_dim)
        self.message = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim) for _ in range(self.rounds))
        self.update = nn.ModuleList(nn.Linear(2 * hidden_dim, hidden_dim) for _ in range(self.rounds))
        self.readout = nn.Linear(hidden_dim, spec.n_slots)

    def forward(
        self,
        *,
        p: torch.Tensor,
        x: torch.Tensor,
        h: torch.Tensor | None = None,
        s: Any = None,
        gt: Any = None,
        k_slots: int | None = None,
        mask: Any = None,
    ) -> torch.Tensor:
        if h is None:
            raise ValueError("GraphNetProvider needs agent hidden states h")

        w = fixed_affinity(p, sigma=self.sigma, knn=self.knn)
        # sg(h): read the agents' state, never push gradient back into it
        z = F.relu(self.encode(torch.cat([x, h.detach()], dim=-1)))

        deg = w.sum(-1, keepdim=True).clamp(min=1e-8)
        for msg, upd in zip(self.message, self.update):
            neighbours = torch.matmul(w, msg(z)) / deg   # degree-normalised aggregation
            z = F.relu(upd(torch.cat([z, neighbours], dim=-1)))

        logits = self.readout(z)
        return F.softmax(logits / max(self.temperature, 1e-6), dim=-1)
