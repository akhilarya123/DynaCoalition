"""Adapter: a flat value mixer presented as a coalition mixer.

There are two mixer shapes in this codebase:

* **value mixers** -- ``(values (B, T, n), state) -> (B, T, 1)``: ``QMixer``,
  ``VDNMixer``. VAST-spatial also builds one internally, over K sub-teams.
* **coalition mixers** -- ``(q_sel, h, x, s, p, *, gt, mask, detach,
  temperature) -> (Q_tot, S, aux)``: ``CoalitionMix`` and ``VASTSpatial``.

The training loop should not have to know which kind it is holding, and
``work_division.md`` forbids a central ``--algo`` dispatch, so the QMIX and VDN
baselines are wrapped here instead. They feed every agent's utility straight to
the value mixer and report ``S = None``.

``S = None`` means "this method has no memberships". The loop turns that into
``assignments = -1`` in the dumped records, which is what leaves the ARI and
switch-rate cells empty rather than a misleading zero (akhil.md, question 5).
"""

from __future__ import annotations

from typing import Any

import torch.nn as nn

from dc.contracts import EnvSpec, resolve

__all__ = ["FlatTeamMixer", "build_flat"]


class FlatTeamMixer(nn.Module):
    """Wraps a value mixer so it answers the coalition-mixer call."""

    def __init__(self, spec: EnvSpec, mixer: nn.Module) -> None:
        super().__init__()
        self.spec = spec
        self.mixer = mixer

    def forward(
        self,
        q_sel: Any,
        h: Any = None,
        x: Any = None,
        s: Any = None,
        p: Any = None,
        *,
        gt: Any = None,
        mask: Any = None,
        detach: bool = False,
        temperature: float = 1.0,
    ) -> tuple[Any, None, dict[str, Any]]:
        """``q_sel`` ``(B, T, N)`` -> ``(Q_tot (B, T, 1), None, aux)``.

        ``h``, ``x``, ``p``, ``gt``, ``mask``, ``detach`` and ``temperature``
        are accepted and ignored: a flat mixer has no memberships to detach or
        sharpen.
        """
        return self.mixer(q_sel, s), None, {"W": None, "m": None, "z": None}


def build_flat(
    spec: EnvSpec,
    base: str = "dc.mixers.qmix:QMixer",
    base_kwargs: dict[str, Any] | None = None,
) -> FlatTeamMixer:
    """Factory for configs: ``target: dc.mixers.flat:build_flat``.

    Builds ``base`` over **all N agents** (unlike VAST-spatial, which builds the
    same mixer over its K sub-teams).
    """
    mixer = resolve(base)(n_agents=spec.n_agents, state_dim=spec.state_dim, **(base_kwargs or {}))
    return FlatTeamMixer(spec, mixer)
