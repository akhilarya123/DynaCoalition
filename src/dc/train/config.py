"""Config loading: base + env + algo, merged, with the EnvSpec built from it.

Three layers, in order of precedence: ``configs/base.yaml`` (shared defaults),
then ``configs/env/*.yaml`` (team size and physics), then ``configs/algo/*.yaml``
(which mixer and membership provider). Each later layer overrides keys from the
earlier ones; everything it does not mention is inherited.

Nothing here knows the names of any algorithm. A config names a dotted path and
``dc.contracts.resolve`` imports it, which is what keeps a central ``--algo``
dispatch out of the codebase (work_division.md).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from dc.contracts import ContractError, EnvSpec, k_slots_for

__all__ = ["deep_merge", "load_config", "spec_from_config", "build_component"]


def deep_merge(base: dict, override: dict) -> dict:
    """Recursive dict merge; ``override`` wins at every leaf."""
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(*paths: str | Path) -> dict:
    """Merge yaml files left to right."""
    cfg: dict[str, Any] = {}
    for path in paths:
        if path is None:
            continue
        text = Path(path).read_text()
        cfg = deep_merge(cfg, yaml.safe_load(text) or {})
    return cfg


def spec_from_config(cfg: dict) -> EnvSpec:
    """Build the EnvSpec, applying the K = N/2 rule unless overridden."""
    env = dict(cfg.get("env") or {})
    env.pop("target", None)
    env.pop("physics", None)
    missing = {"n_agents", "n_packages", "obs_dim", "state_dim", "x_dim"} - set(env)
    if missing:
        raise ContractError(f"config env section is missing {sorted(missing)}")

    k_override = cfg.get("k_slots")
    spec = EnvSpec(**env, k_slots_override=k_override)
    if k_override is None and spec.k_slots != k_slots_for(spec.n_agents):
        raise ContractError("k_slots rule broken")  # defensive; EnvSpec owns the rule
    return spec


def build_component(entry: dict | None, *args: Any, **extra: Any) -> Any:
    """Build one ``{target: "pkg.mod:Attr", args: {...}}`` entry, or None."""
    from dc.contracts import resolve

    if not entry:
        return None
    if "target" not in entry:
        raise ContractError(f"component entry needs a 'target': {entry}")
    kwargs = dict(entry.get("args") or {})
    kwargs.update(extra)
    return resolve(entry["target"])(*args, **kwargs)
