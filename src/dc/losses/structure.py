"""The four structure losses that shape memberships (Architecture.md Section 5).

    L = L_TD + b_cut*L_cut + b_cap*L_cap + b_sharp*L_sharp + b_temp*L_temp

These are the *only* thing training the memberships in the Detached ablation,
and they act alongside the TD gradient in the full method. So they are not a
detail: they define what "structure alone" means, which is one half of the
comparison the project exists to make.

**They always use the un-detached ``S``.** The detach flag blocks the *TD*
gradient into the membership network; if these losses were detached too, the
ablation's graph net would receive no gradient at all and would stay random.

Shapes: ``S`` is ``(B, T, N, K+1)``, ``W`` is ``(B, T, N, N)``, ``mask`` is
``(B, T, 1)``. Every average is masked, so padded steps never contribute.
"""

from __future__ import annotations

import torch

from dc.contracts import ContractError

__all__ = [
    "cut_loss",
    "cap_loss",
    "sharpness_loss",
    "temporal_loss",
    "background_loss",
    "structure_losses",
]


def _masked_mean(per_step: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over real steps only. ``per_step`` is ``(B, T)``, ``mask`` ``(B, T, 1)``."""
    m = mask.squeeze(-1)
    return (per_step * m).sum() / m.sum().clamp(min=1.0)


def cut_loss(S: torch.Tensor, W: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Normalised min-cut: ``-Tr(Sc' W Sc) / Tr(Sc' D Sc)``, the MinCutPool term.

    Pulls strongly linked agents into the same coalition. Computed on the
    coalition columns only (background excluded), per timestep, then averaged
    over real steps.

    Keep its weight small: ``W`` is distance-based, so this term always pulls
    toward *spatial* groups, and the full method has to outweigh that pull to
    learn anything non-spatial (PROJECT_CONTEXT.md Section 6).

    Degenerate solutions score -1 here (everyone in one coalition, or perfectly
    uniform rows), which is exactly why the cap and sharpness terms exist.
    """
    sc = S[..., 1:]                                            # drop background
    assoc = torch.einsum("btnk,btnm,btmk->bt", sc, W, sc)      # Tr(Sc' W Sc)
    degree = W.sum(-1)                                         # (B, T, N)
    vol = torch.einsum("btnk,btn,btnk->bt", sc, degree, sc)    # Tr(Sc' D Sc)
    return _masked_mean(-assoc / (vol + eps), mask)


def cap_loss(S: torch.Tensor, mask: torch.Tensor, cap: float) -> torch.Tensor:
    """``(1/K) sum_k ReLU(m_k - cap)^2`` -- stops one coalition absorbing everyone.

    ``cap`` is a tuned hyperparameter and must NOT be set from task knowledge
    (such as "three agents per package"); doing so would leak the answer the
    grouping is supposed to discover.
    """
    m_k = S[..., 1:].sum(dim=2)                                # (B, T, K)
    penalty = torch.relu(m_k - cap).pow(2).mean(dim=-1)        # (B, T)
    return _masked_mean(penalty, mask)


def sharpness_loss(S: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Row entropy, averaged over agents: ``-sum_k S log S`` over all K+1 columns.

    Minimising it pushes memberships toward hard assignments. Held small for
    most of training and raised only at the end: sharpening early saturates the
    softmax, the TD gradient into the graph net vanishes, and the full method
    silently becomes the ablation (Architecture.md Section 7).
    """
    entropy = -(S.clamp(min=eps).log() * S).sum(-1).mean(-1)   # (B, T)
    return _masked_mean(entropy, mask)


def temporal_loss(S: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``(1/N) sum_i ||S_i^t - S_i^{t-1}||^2`` -- discourages flickering.

    Coalitions should persist while the task is static and re-form after a
    delivery, not churn every step.
    """
    if S.shape[1] < 2:
        return S.new_zeros(())
    delta = (S[:, 1:] - S[:, :-1]).pow(2).sum(-1).mean(-1)     # (B, T-1)
    return _masked_mean(delta, mask[:, 1:])


def background_loss(S: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean background mass -- a small price for belonging to no coalition.

    NOT in Architecture.md Section 5. Added because the background column
    creates a free degenerate optimum that we hit in practice: put every agent
    in column 0 and the coalition columns are empty, so the cut term gives ~0
    and the cap penalty gives 0, while a hard background assignment also
    minimises the entropy term. Sharpening then pays for nothing, k_eff falls
    below 1, and the memberships carry no grouping at all.

    Keep the weight small. The background slot exists so that genuinely
    unassigned agents still receive TD gradient (Architecture.md Section 4),
    and this term should discourage hiding there, not forbid it.
    """
    return _masked_mean(S[..., 0].mean(-1), mask)


def structure_losses(
    S: torch.Tensor,
    W: torch.Tensor,
    mask: torch.Tensor,
    *,
    cap: float,
    betas: dict[str, float],
) -> dict[str, torch.Tensor]:
    """All four terms plus their weighted total, as the interface in Architecture.md Section 8.

    ``betas`` keys: ``cut``, ``cap``, ``sharp``, ``temp``, ``bg``. Missing keys weigh 0.
    """
    if S.dim() != 4:
        raise ContractError(f"S must be (B, T, N, K+1), got {tuple(S.shape)}")
    if W.shape[:2] != S.shape[:2] or W.shape[-1] != S.shape[2]:
        raise ContractError(f"W {tuple(W.shape)} does not match S {tuple(S.shape)}")

    out = {
        "cut": cut_loss(S, W, mask),
        "cap": cap_loss(S, mask, cap),
        "sharp": sharpness_loss(S, mask),
        "temp": temporal_loss(S, mask),
        "bg": background_loss(S, mask),
    }
    out["total"] = sum(float(betas.get(k, 0.0)) * v for k, v in out.items())
    return out
