from __future__ import annotations

import hashlib
from datetime import datetime, timezone

from parallax.core.event_log import EventLog
from parallax.core.events import Event, EventType

from .llm import LLMClient


class Agent:
    """Base class. Every LLM call is logged with prompt hash + model, so runs are auditable."""
    role = "agent"

    def __init__(self, llm: LLMClient, log: EventLog) -> None:
        self.llm, self.log = llm, log

    def _call(self, system: str, user: str) -> str:
        out = self.llm.complete(system, user)
        now = datetime.now(timezone.utc)
        self.log.append(Event(
            type=EventType.AGENT_CALL, event_time=now, known_time=now, source=self.role,
            payload={"model": self.llm.model,
                     "prompt_sha256": hashlib.sha256((system + user).encode()).hexdigest(),
                     "system": system, "user": user, "output": out}))
        return out
