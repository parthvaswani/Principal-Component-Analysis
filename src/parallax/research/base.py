from __future__ import annotations

import hashlib
from datetime import UTC, datetime

from parallax.core.event_log import EventLog
from parallax.core.events import Event, EventType

from .llm import LLMClient, LLMError, LLMResult, SpendGuard


class Agent:
    """Base class. Every LLM call is metered (SpendGuard) and logged with prompt hash + model."""
    role = "agent"

    def __init__(self, llm: LLMClient, log: EventLog, guard: SpendGuard | None = None) -> None:
        self.llm, self.log, self.guard = llm, log, guard

    def _call(self, system: str, documents: list[str], question: str, schema: dict) -> LLMResult:
        if self.guard:
            self.guard.check()
        h = hashlib.sha256("\x1f".join([system, *documents, question]).encode()).hexdigest()
        now = datetime.now(UTC)
        base = {"model": self.llm.model, "prompt_sha256": h, "n_documents": len(documents),
                "question": question}
        try:
            res = self.llm.complete_json(system, documents, question, schema)
        except LLMError as e:
            if self.guard:
                self.guard.record(self.llm.model, 0.0)
            self.log.append(Event(type=EventType.AGENT_CALL, event_time=now, known_time=now, source=self.role,
                                  payload={**base, "error": str(e)}))
            raise
        if self.guard:
            self.guard.record(res.model, res.cost_usd, res.usage)
        self.log.append(Event(type=EventType.AGENT_CALL, event_time=now, known_time=now, source=self.role,
                              payload={**base, "served_by": res.model, "usage": res.usage,
                                       "cost_usd": res.cost_usd, "output": res.text}))
        return res
