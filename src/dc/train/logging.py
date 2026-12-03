"""Run directories, ``metrics.csv`` rows, and the training clock.

The trainer owns its own columns in ``metrics.csv`` and never touches the three
Akhil's evaluator fills in afterwards (``ari_contact``, ``ari_all``,
``switch_rate``). Every row carries all 15 agreed columns, with empty cells for
whatever a method cannot report, so a method without memberships still writes a
well-formed row (akhil.md, questions 5 and 6).

``wall_clock_s`` is **cumulative training seconds**: collection plus learning,
with evaluation and record dumping excluded. The overhead table divides it by
env steps to compare methods, and methods differ in how much they dump, so
counting eval time would measure our IO rather than the method.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import yaml

from dc.contracts import METRICS_COLUMNS, blank_metrics_row

__all__ = ["TrainClock", "RunLogger", "run_id_for"]


def run_id_for(algo: str, n_agents: int, seed: int) -> str:
    """``{algo}_n{N}_s{seed}`` -- unique per run, and readable in a figure legend."""
    return f"{algo}_n{int(n_agents)}_s{int(seed)}"


class TrainClock:
    """Wall clock that runs during training and pauses during evaluation."""

    def __init__(self, initial: float = 0.0) -> None:
        self._total = float(initial)  # non-zero when resuming from a checkpoint
        self._started: float | None = None

    def __enter__(self) -> "TrainClock":
        self._started = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._started is not None:
            self._total += time.perf_counter() - self._started
            self._started = None

    @property
    def seconds(self) -> float:
        running = 0.0 if self._started is None else time.perf_counter() - self._started
        return self._total + running


class RunLogger:
    """One run directory: ``config.yaml``, ``metrics.csv``, ``summary.json``."""

    def __init__(self, root: str | Path, run_id: str, config: dict | None = None) -> None:
        self.run_dir = Path(root) / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.metrics_path = self.run_dir / "metrics.csv"
        if config is not None:
            (self.run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        if not self.metrics_path.exists():
            with self.metrics_path.open("w", newline="") as fh:
                csv.DictWriter(fh, fieldnames=list(METRICS_COLUMNS)).writeheader()

    def log(self, **values: Any) -> dict[str, Any]:
        """Append one evaluation point. Unknown column names are rejected."""
        row = blank_metrics_row(run_id=self.run_id, **values)
        with self.metrics_path.open("a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=list(METRICS_COLUMNS)).writerow(
                {k: ("" if v is None else v) for k, v in row.items()}
            )
        return row

    def write_summary(self, **values: Any) -> None:
        """Free-form run summary. Not part of the frozen schema."""
        (self.run_dir / "summary.json").write_text(json.dumps(values, indent=2, default=str))
