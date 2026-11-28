"""Locked holdout. Research code calls assert_research_safe(dates) before fitting or scoring.

Unlocking requires a written reason and is recorded in the hypothesis registry permanently.
After that the holdout is "burned": still usable, but any later result on it is no longer a
clean out-of-sample test, and the UI says so.
"""
from __future__ import annotations

import bisect
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import yaml

from .registry import HypothesisRegistry

UNLOCK_NAME = "HOLDOUT_UNLOCK"


class HoldoutViolation(RuntimeError):
    pass


class HoldoutGuard:
    def __init__(self, start: date, registry: HypothesisRegistry) -> None:
        self.start = start
        self.registry = registry
        self._unlocked = False

    @classmethod
    def from_yaml(cls, path: str | Path, registry: HypothesisRegistry) -> HoldoutGuard:
        d = yaml.safe_load(Path(path).read_text())
        start = d["start"]
        return cls(start if isinstance(start, date) else date.fromisoformat(str(start)), registry)

    @property
    def burned(self) -> bool:
        return any(r["name"] == UNLOCK_NAME and r["params"].get("start") == self.start.isoformat()
                   for r in self.registry.rows())

    def cutoff_index(self, dates: Sequence[date]) -> int:
        """Number of leading (sorted) dates strictly before the holdout."""
        return bisect.bisect_left(list(dates), self.start)

    def assert_research_safe(self, dates: Sequence[date]) -> None:
        if self._unlocked:
            return
        bad = [d for d in dates if d >= self.start]
        if bad:
            raise HoldoutViolation(f"{len(bad)} dates fall in the locked holdout (>= {self.start}); "
                                   "truncate with cutoff_index() or unlock(reason) deliberately")

    def unlock(self, reason: str) -> None:
        if not reason.strip():
            raise ValueError("unlocking the holdout needs a written reason")
        self.registry.register(UNLOCK_NAME, {"start": self.start.isoformat()}, note=reason.strip())
        self._unlocked = True
