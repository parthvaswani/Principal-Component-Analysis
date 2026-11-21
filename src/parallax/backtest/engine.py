"""Event-replay backtester (skeleton).

Principle: reuse the SAME RiskEngine / OrderManager as live. Only swap the clock, the data
source (PITStore.as_of) and the broker (a slippage- and borrow-aware simulator).
Log every hypothesis tested in `hypotheses` so multiple-testing can be corrected for later.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime


@dataclass
class HypothesisRegistry:
    tested: list[dict] = field(default_factory=list)

    def register(self, name: str, params: dict) -> int:
        self.tested.append({"name": name, "params": params})
        return len(self.tested)


def replay_dates(start: datetime, end: datetime, step_days: int = 1):
    # TODO: use a trading calendar, not naive date arithmetic
    from datetime import timedelta
    t = start
    while t <= end:
        yield t
        t += timedelta(days=step_days)
