"""Uniform-S control: every agent spread equally over every slot, no noise.

This exists to split a confound in decisions/abhishek.md Section 3.14. The
``random_s`` control (fresh Dirichlet noise every step) scored **best** of all
six providers at N=6 -- better than the learned memberships and better than
ground truth. Two different stories explain that, and the Dirichlet control
cannot tell them apart:

1. **Expressiveness.** When ``S`` spreads mass widely, every slot receives a
   little of every agent, so each ``Q_k`` is roughly a scaled copy of the whole
   team's utility sum and ``Q_tot = sum_k g_k(Q_k)`` becomes a flexible learned
   monotone curve on top of VDN -- strictly more expressive than QMIX's single
   hypernetwork mixer. Under this story the *noise* is irrelevant and only the
   spreading matters.
2. **Regularisation.** Resampling the memberships every step perturbs the mixer
   constantly, like dropout, and that is what buys the gain. Under this story
   the *spreading* is irrelevant and only the noise matters.

``UniformProvider`` is the discriminator: maximal spreading, **zero** noise.
``S[i, k] = 1/(K+1)`` for every agent, slot and timestep, forever.

* If it matches ``random_s``, story 1 holds: the gain is the mixer's functional
  form, and coalition discovery contributes nothing at all.
* If it falls short of ``random_s``, story 2 holds and the noise was doing the
  work, which would make ``random_s`` a regularisation result rather than a
  statement about coalitions.

Either way the answer is interpretable, which is why this is worth five runs.
It is parameter-free and deterministic, so nothing trains ``S`` and the
structure losses have nothing to shape -- exactly like ``random_s``.
"""

from __future__ import annotations

from typing import Any

from dc.membership._xp import is_torch

__all__ = ["UniformProvider"]


class UniformProvider:
    def forward(self, *, p: Any, x: Any = None, h: Any = None, s: Any = None,
                gt: Any = None, k_slots: int, mask: Any = None) -> Any:
        b, t, n = (int(d) for d in p.shape[:3])
        k1 = k_slots + 1
        if is_torch(p):
            import torch

            return torch.full((b, t, n, k1), 1.0 / k1, dtype=torch.float32, device=p.device)
        import numpy as np

        return np.full((b, t, n, k1), 1.0 / k1, dtype="float32")
