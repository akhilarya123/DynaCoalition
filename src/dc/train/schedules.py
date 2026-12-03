"""Linear schedules for epsilon, the softmax temperature and beta_sharp.

All three are driven by training progress in [0, 1], not by step counts, so a
config does not have to be rewritten when the budget changes.

Two of them exist for one specific failure mode. If the membership softmax
sharpens early, it saturates, the TD gradient into the graph net vanishes, and
the Full method silently becomes the Detached ablation -- the experiment would
then compare a variant against itself and report a null. So temperature and
``beta_sharp`` are held flat for most of training and only moved near the end
(Architecture.md Section 7), and ``grad_gnn_td`` is logged to catch it if it
happens anyway.
"""

from __future__ import annotations

from dataclasses import dataclass

from dc.contracts import ContractError

__all__ = ["LinearSchedule", "schedules_from_config"]


@dataclass(frozen=True)
class LinearSchedule:
    """Hold ``start`` until ``anneal_start_frac``, then move linearly to ``end``.

    ``anneal_frac`` is the fraction of total training spent annealing. With
    ``anneal_start_frac=0.0`` and ``anneal_frac=0.5`` the value anneals over
    the first half (epsilon); with ``anneal_start_frac=0.8`` it stays flat for
    80% of training and then moves (temperature, beta_sharp).
    """

    start: float
    end: float
    anneal_frac: float = 1.0
    anneal_start_frac: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.anneal_start_frac <= 1.0:
            raise ContractError(f"anneal_start_frac must be in [0, 1], got {self.anneal_start_frac}")
        if not 0.0 < self.anneal_frac <= 1.0:
            raise ContractError(f"anneal_frac must be in (0, 1], got {self.anneal_frac}")

    def __call__(self, progress: float) -> float:
        """``progress`` is env steps done / total, clamped to [0, 1]."""
        p = min(max(float(progress), 0.0), 1.0)
        if p <= self.anneal_start_frac:
            return float(self.start)
        span = min(self.anneal_frac, max(1e-9, 1.0 - self.anneal_start_frac))
        frac = min(1.0, (p - self.anneal_start_frac) / span)
        return float(self.start + frac * (self.end - self.start))


def schedules_from_config(cfg: dict) -> dict[str, LinearSchedule]:
    """Build every schedule named in ``configs/base.yaml`` under ``schedules``."""
    out = {}
    for name, spec in (cfg or {}).items():
        unknown = set(spec) - {"start", "end", "anneal_frac", "anneal_start_frac"}
        if unknown:
            raise ContractError(f"schedule '{name}' has unknown keys: {sorted(unknown)}")
        out[name] = LinearSchedule(**spec)
    return out
