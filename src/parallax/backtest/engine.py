"""Backtester (skeleton; built in Phase 4).

Principle: replay point-in-time data, generate tickets with the SAME signal code and RiskEngine
used for live research, and simulate fills with costs and borrow. There is no live broker to
swap in: the live path ends at a ticket the PM places by hand.

Every parameter combination tried goes through backtest.registry.HypothesisRegistry, and
evaluation dates go through backtest.holdout.HoldoutGuard.
"""
from __future__ import annotations

from datetime import datetime, timedelta

from .registry import HypothesisRegistry

__all__ = ["HypothesisRegistry", "replay_dates"]


def replay_dates(start: datetime, end: datetime, step_days: int = 1):
    # TODO(Phase 4): use a trading calendar, not naive date arithmetic
    t = start
    while t <= end:
        yield t
        t += timedelta(days=step_days)
