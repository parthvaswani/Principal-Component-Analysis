"""Decision journal: log WHY you sized/overrode, before outcomes are known."""
from __future__ import annotations

from datetime import UTC, datetime

from parallax.core.event_log import EventLog
from parallax.core.events import Event, EventType


def record(log: EventLog, ticker: str, action: str, rationale: str, overrode_agent: bool = False) -> None:
    now = datetime.now(UTC)
    log.append(Event(type=EventType.PM_DECISION, event_time=now, known_time=now, source="pm",
                     payload={"ticker": ticker, "action": action, "rationale": rationale,
                              "overrode_agent": overrode_agent}))


def override_red_team(log: EventLog, thesis_id: str, ticker: str, reason: str) -> None:
    """PM overrides a red-team 'reject'. Requires a written reason; the override is permanent record."""
    if len(reason.strip()) < 10:
        raise ValueError("an override needs a written reason (at least a sentence)")
    now = datetime.now(UTC)
    log.append(Event(type=EventType.PM_DECISION, event_time=now, known_time=now, source="pm",
                     payload={"action": "override_red_team", "thesis_id": thesis_id, "ticker": ticker,
                              "rationale": reason.strip(), "overrode_agent": True}))
