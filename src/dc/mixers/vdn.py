"""VDN: the team value is the plain sum of utilities (Sunehag et al., 2017).

The simplest baseline and our sanity check. It has no parameters and ignores
the state, so it is also the clearest statement of what QMIX and CoalitionMix
add: a state-conditioned, nonlinear, still-monotone combination.

It matters for one argument in particular. A *linear* ``g`` in CoalitionMix
would make coalitions unable to model interactions among their members
(Architecture.md Section 4), and VDN is what that degenerate case looks like,
so having it in the ladder keeps the claim honest.

The constructor takes ``n_agents`` and ``state_dim`` and ignores them, so every
value mixer is built the same way by ``dc.mixers.flat:build_flat``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from dc.contracts import ContractError

__all__ = ["VDNMixer"]


class VDNMixer(nn.Module):
    """Sum mixer: ``(B, T, n_agents)`` -> ``(B, T, 1)``. Parameter-free."""

    def __init__(self, n_agents: int | None = None, state_dim: int | None = None) -> None:
        super().__init__()
        self.n_agents = n_agents  # kept for interface parity; never enforced

    def forward(self, values: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
        if values.dim() != 3:
            raise ContractError(f"values must be (B, T, n_agents), got {tuple(values.shape)}")
        return values.sum(dim=-1, keepdim=True)
