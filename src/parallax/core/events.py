"""Event schema. The append-only event log is the source of truth for everything."""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class EventType(str, Enum):
    DATA_ARRIVED = "data.arrived"
    AGENT_CALL = "agent.call"                 # prompt hash, model, version, output
    THESIS_WRITTEN = "research.thesis_written"
    RED_TEAM_REVIEW = "research.red_team_review"
    ORDER_PROPOSED = "pm.order_proposed"
    PM_DECISION = "pm.decision"               # your decision journal entries
    RISK_DECISION = "risk.decision"
    ORDER_SUBMITTED = "exec.order_submitted"
    FILL = "exec.fill"
    RECONCILIATION = "exec.reconciliation"
    KILL_SWITCH = "risk.kill_switch"


class Event(BaseModel):
    id: UUID = Field(default_factory=uuid4)
    type: EventType
    event_time: datetime        # when it happened in the world
    known_time: datetime        # when WE could first have known it (point-in-time!)
    recorded_time: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source: str
    payload: dict[str, Any]
