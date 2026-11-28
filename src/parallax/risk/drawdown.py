from __future__ import annotations

from enum import StrEnum

from .limits import Limits
from .types import Portfolio


class DDState(StrEnum):
    NORMAL = "normal"
    REDUCE = "reduce"   # soft stop: gross cap multiplied down
    HALT = "halt"       # hard stop: only risk-reducing orders allowed


def drawdown_state(pf: Portfolio, limits: Limits) -> DDState:
    if pf.high_water_mark <= 0:
        return DDState.NORMAL
    dd = 1.0 - pf.nav / pf.high_water_mark
    if dd >= limits.dd_hard_pct:
        return DDState.HALT
    if dd >= limits.dd_soft_pct:
        return DDState.REDUCE
    return DDState.NORMAL
