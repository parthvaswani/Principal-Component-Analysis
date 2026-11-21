"""Order management: the ONLY path from a proposal to a broker.

proposal -> risk check -> (log) -> broker -> fill -> (log) -> reconcile
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone

from parallax.core.event_log import EventLog
from parallax.core.events import Event, EventType
from parallax.risk.engine import RiskEngine
from parallax.risk.types import Order, Portfolio

from .broker import Broker


def _now() -> datetime:
    return datetime.now(timezone.utc)


class OrderManager:
    def __init__(self, risk: RiskEngine, broker: Broker, log: EventLog) -> None:
        self.risk, self.broker, self.log = risk, broker, log

    def submit(self, order: Order, pf: Portfolio, adv: dict[str, float] | None = None) -> bool:
        d = self.risk.check(order, pf, adv)
        self.log.append(Event(type=EventType.RISK_DECISION, event_time=_now(), known_time=_now(),
                              source="risk", payload={"order": asdict(order), "approved": d.approved,
                                                      "reasons": d.reasons, "dd_state": d.dd_state.value}))
        if not d.approved:
            return False
        fill = self.broker.submit(order)
        if fill:
            self.log.append(Event(type=EventType.FILL, event_time=_now(), known_time=_now(),
                                  source="broker", payload=asdict(fill)))
        return True

    def reconcile(self, internal_positions: dict[str, float]) -> dict[str, tuple[float, float]]:
        """Return {symbol: (ours, broker)} for every mismatch. Non-empty => engage kill switch."""
        theirs = self.broker.positions()
        syms = set(internal_positions) | set(theirs)
        return {s: (internal_positions.get(s, 0.0), theirs.get(s, 0.0))
                for s in syms if abs(internal_positions.get(s, 0.0) - theirs.get(s, 0.0)) > 1e-9}
