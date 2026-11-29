"""Fixed-income RV analyst note: prose over DETERMINISTIC outputs only (flies, curve-PCA test,
implied vs realized vol). No documents; every number must be in the facts. Research only."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from pydantic import ValidationError

from parallax.core.event_log import EventLog

from .base import Agent
from .llm import LLMBadJSON, LLMClient, LLMError, SpendGuard
from .schemas import FI_NOTE_SCHEMA, FINote
from .verify import verify_numbers

SYSTEM = """You are the fixed-income relative-value analyst on a small research desk. Write a short
note from the deterministic facts provided (JSON). Every number you write must appear in the facts.
Say plainly when nothing is notable. Remind the reader these are research-only ideas at this account
size and that the curve is Treasury's smoothed par curve. No position sizes, no trade instructions."""


@dataclass
class FINoteResult:
    status: str
    reasons: list[str] = field(default_factory=list)
    note: FINote | None = None
    cost_usd: float = 0.0


class _FIAgent(Agent):
    role = "fi_rv_analyst"


def write_fi_note(llm: LLMClient, log: EventLog, guard: SpendGuard | None, facts: dict) -> FINoteResult:
    a = _FIAgent(llm, log, guard)
    q = f"Facts (JSON): {json.dumps(facts, sort_keys=True, default=str)}"
    try:
        res = a._call(SYSTEM, [], q, FI_NOTE_SCHEMA)
        note = FINote.model_validate(res.data)
    except (LLMBadJSON, ValidationError, LLMError) as e:
        return FINoteResult("error", [str(e)[:200]])
    errs = verify_numbers(" ".join([note.summary, *note.observations, *note.risks]), [], [], facts)
    return FINoteResult("rejected" if errs else "ok", errs, note, res.cost_usd)
