"""Decision journal: log WHY you sized/overrode, before outcomes are known."""
from __future__ import annotations

from datetime import datetime, timezone

from parallax.core.event_log import EventLog
from parallax.core.events import Event, EventType


def record(log: EventLog, ticker: str, action: str, rationale: str, overrode_agent: bool = False) -> None:
    now = datetime.now(timezone.utc)
    log.append(Event(type=EventType.PM_DECISION, event_time=now, known_time=now, source="pm",
                     payload={"ticker": ticker, "action": action, "rationale": rationale,
                              "overrode_agent": overrode_agent}))
