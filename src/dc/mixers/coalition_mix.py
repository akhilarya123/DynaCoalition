"""CoalitionMix: QMIX with a different mixer. This is the method.

Instead of mixing all N utilities in one flat monotone function, agents are
softly grouped into coalitions each step, utilities are pooled per coalition,
and one shared monotone network combines the coalition values
(Architecture.md Section 4)::

    Q_k   = sum_i S_mix[i,k] * w_i * q_i          pooled coalition value
    m_k   = sum_i S_mix[i,k]                      coalition size
    z_k   = sum_i S_mix[i,k] * x_i / (m_k + eps)  member features
    Q_tot = b(s) + sum_{k>=1} [ g(Q_k; phi_k) - g(0; phi_k) ] + g_bg(Q_0; s)

with ``phi_k = (s, z_k, m_k)``.

Five details that each kill a specific failure, and each has a test:

* **One shared ``g``** applied to every slot, then summed. Slot labels are
  arbitrary and can permute between steps, so a per-slot mixer would make
  ``Q_tot`` depend on labelling.
* **Subtracting ``g(0; phi_k)``** makes an empty slot contribute exactly zero.
* **``g_bg``**, a separate head for the background column, so agents in no
  coalition still receive TD gradient.
* **Non-negative weights everywhere** (``softplus`` on ``w_i``, ``abs`` on the
  hypernetwork weights, monotone activations), giving
  ``dQ_tot/dq_i >= 0`` -- the IGM property that justifies decentralised greedy
  execution.
* **``detach``** controls the whole experiment: ``S_mix = sg(S)`` blocks the TD
  gradient into the membership network, and *everything* downstream uses
  ``S_mix``, including ``m_k`` and ``z_k``, so no gradient leaks around the back.

``g`` and ``g_bg`` are deliberately **nonlinear**. With a linear ``g`` a
coalition could not model interactions among its members.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from dc.contracts import ContractError, EnvSpec
from dc.membership.graph_net import GraphNetProvider, fixed_affinity

__all__ = ["MonotoneSlotNet", "CoalitionMix"]


class MonotoneSlotNet(nn.Module):
    """One shared ``g(q; phi)``: scalar in, scalar out, increasing in ``q``.

    The conditioning ``phi`` enters through a hypernetwork that produces the
    weights, exactly as in QMIX, so ``g`` can depend on the state and the
    coalition's composition without breaking monotonicity in ``q``.
    """

    def __init__(self, cond_dim: int, *, embed_dim: int = 32, hyper_hidden: int = 64,
                 quadratic: bool = False) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        # 3.40: an EXPLICIT superadditive term. The elu branch above can curve
        # -- 25% of its units sit on the bent side in a trained run -- but it
        # learns a map that is straight to within 0.5% over the operating
        # range, so a coalition's value is (near) proportional to the sum of
        # its members' Q. That cannot express "this crew is worth much more
        # once it reaches the size the package needs", which is the whole
        # point of a coalition value. relu(q)^2 with a non-negative
        # coefficient adds that curvature while keeping dg/dq >= 0, so IGM
        # and decentralised greedy execution still hold.
        self.quadratic = bool(quadratic)
        self.hyper_c = nn.Linear(cond_dim, 1) if self.quadratic else None
        self.hyper_w1 = nn.Sequential(
            nn.Linear(cond_dim, hyper_hidden), nn.ReLU(), nn.Linear(hyper_hidden, embed_dim)
        )
        self.hyper_w2 = nn.Sequential(
            nn.Linear(cond_dim, hyper_hidden), nn.ReLU(), nn.Linear(hyper_hidden, embed_dim)
        )
        self.hyper_b1 = nn.Linear(cond_dim, embed_dim)

    def forward(self, q: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        """``q`` ``(..., 1)`` and ``phi`` ``(..., cond_dim)`` -> ``(..., 1)``."""
        w1 = torch.abs(self.hyper_w1(phi))
        w2 = torch.abs(self.hyper_w2(phi))
        b1 = self.hyper_b1(phi)
        out = (F.elu(q * w1 + b1) * w2).sum(-1, keepdim=True)
        if self.hyper_c is not None:
            # softplus keeps c >= 0; relu(q) keeps the term inert for q < 0, so
            # d/dq [c*relu(q)^2] = 2*c*relu(q) >= 0 everywhere.
            out = out + F.softplus(self.hyper_c(phi)) * F.relu(q).pow(2)
        return out


class CoalitionMix(nn.Module):
    def __init__(
        self,
        spec: EnvSpec,
        *,
        membership: Any = None,
        detach: bool = False,
        embed_dim: int = 32,
        hyper_hidden: int = 64,
        quadratic: bool = False,
        agent_hidden_dim: int = 64,
        sigma: float = 0.5,
        knn: int = 6,
        eps: float = 1e-8,
        **graph_kwargs: Any,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.detach = bool(detach)
        self.sigma, self.knn, self.eps = float(sigma), int(knn), float(eps)

        # No provider named -> the learned graph net (Full / Detached).
        # A provider named -> one of Akhil's controls, used as-is.
        self.membership = membership if membership is not None else GraphNetProvider(
            spec, agent_hidden_dim=agent_hidden_dim, sigma=sigma, knn=knn, **graph_kwargs
        )

        cond_dim = spec.state_dim + spec.x_dim + 1          # phi_k = (s, z_k, m_k)
        self.g = MonotoneSlotNet(cond_dim, embed_dim=embed_dim, hyper_hidden=hyper_hidden,
                                 quadratic=quadratic)
        self.g_bg = MonotoneSlotNet(spec.state_dim, embed_dim=embed_dim, hyper_hidden=hyper_hidden)
        self.w_head = nn.Sequential(                          # per-agent weight w_i >= 0
            nn.Linear(agent_hidden_dim + spec.state_dim, hyper_hidden), nn.ReLU(),
            nn.Linear(hyper_hidden, 1),
        )
        self.b = nn.Sequential(                               # state baseline b(s)
            nn.Linear(spec.state_dim, hyper_hidden), nn.ReLU(), nn.Linear(hyper_hidden, 1)
        )

    def _q_tot_for(self, s_mix, q_sel, h, x, s, *, _parts: bool = False):
        """``Q_tot`` for an EXPLICIT membership matrix ``s_mix``.

        Split out of :meth:`forward` so an analysis can hold the Q values and
        the state fixed and vary only the partition -- the measurement 3.39
        and 3.40 both turn on. ``forward`` is the only caller that needs the
        intermediates, so everyone else just gets ``Q_tot``.
        """
        w = F.softplus(self.w_head(torch.cat([h, s.unsqueeze(2).expand(*h.shape[:-1], -1)], -1)))
        weighted = (w.squeeze(-1) * q_sel).unsqueeze(-1)              # (B, T, N, 1)

        q_k = (s_mix * weighted).sum(dim=2)                           # (B, T, K+1)
        m_k = s_mix.sum(dim=2)                                        # (B, T, K+1)
        z_k = torch.einsum("btnk,btnd->btkd", s_mix, x) / (m_k.unsqueeze(-1) + self.eps)

        state = s.unsqueeze(2).expand(-1, -1, self.spec.k_slots, -1)  # slots 1..K
        phi = torch.cat([state, z_k[:, :, 1:], m_k[:, :, 1:, None]], dim=-1)
        q_slots = q_k[:, :, 1:, None]

        # g(Q_k) - g(0): an empty slot contributes exactly zero
        contrib = self.g(q_slots, phi) - self.g(torch.zeros_like(q_slots), phi)
        background = self.g_bg(q_k[:, :, 0:1, None], s.unsqueeze(2))  # (B, T, 1, 1)

        q_tot = self.b(s) + contrib.sum(dim=2) + background.squeeze(2)
        return (q_tot, m_k, z_k) if _parts else q_tot

    def forward(
        self,
        q_sel: torch.Tensor,
        h: torch.Tensor,
        x: torch.Tensor,
        s: torch.Tensor,
        p: torch.Tensor,
        *,
        gt: Any = None,
        mask: Any = None,
        detach: bool | None = None,
        temperature: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        if q_sel.dim() != 3:
            raise ContractError(f"q_sel must be (B, T, N), got {tuple(q_sel.shape)}")
        detach = self.detach if detach is None else bool(detach)

        # The learned provider reads the schedule's temperature; controls ignore it.
        if hasattr(self.membership, "temperature"):
            self.membership.temperature = float(temperature)

        S = self.membership.forward(
            p=p, x=x, h=h, s=s, gt=gt, k_slots=self.spec.k_slots, mask=mask
        )
        # Everything below uses S_mix, so the ablation cannot leak gradient
        # through m_k or z_k. The structure losses keep the raw S.
        s_mix = S.detach() if detach else S

        q_tot, m_k, z_k = self._q_tot_for(s_mix, q_sel, h, x, s, _parts=True)

        aux = {"W": fixed_affinity(p, sigma=self.sigma, knn=self.knn), "m": m_k, "z": z_k}
        return q_tot, S, aux
