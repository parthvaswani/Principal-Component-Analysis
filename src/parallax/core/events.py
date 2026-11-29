"""Event schema. The append-only event log is the source of truth for everything.

There are deliberately no order/fill/reconciliation events: Parallax proposes tickets and the
PM places trades by hand. Positions come back in as a PM-entered book snapshot.
"""
from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class EventType(StrEnum):
    DATA_ARRIVED = "data.arrived"
    AGENT_CALL = "agent.call"                 # prompt hash, model, version, output
    THESIS_WRITTEN = "research.thesis_written"
    THESIS_REJECTED = "research.thesis_rejected"   # failed a deterministic verifier
    RED_TEAM_REVIEW = "research.red_team_review"
    TICKET_PROPOSED = "pm.ticket_proposed"    # ticket + deterministic risk verdict
    PM_DECISION = "pm.decision"               # your decision journal entries
    BOOK_SNAPSHOT = "pm.book_snapshot"        # positions as entered by the PM
    SIGNAL_COMPUTED = "research.signal_computed"  # live-mode signal output
    RISK_DECISION = "risk.decision"
    KILL_SWITCH = "risk.kill_switch"


class Event(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    type: EventType
    event_time: datetime        # when it happened in the world
    known_time: datetime        # when WE could first have known it (point-in-time!)
    recorded_time: datetime = Field(default_factory=lambda: datetime.now(UTC))
    source: str
    payload: dict[str, Any]
