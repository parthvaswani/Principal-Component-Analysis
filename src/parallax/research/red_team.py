"""Red team: tries to BREAK a verified thesis. Must run on a different model family than the analyst.

Every point is checked: cited points must quote verbatim (point-in-time) and their numbers must be
supported; uncited points are allowed but labelled 'speculative'. The verdict is the red team's
judgment; whether a review counts (status ok) needs at least one usable counterargument.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, ValidationError

from parallax.core.events import Event, EventType
from parallax.data.pit_store import Doc

from .base import Agent
from .llm import LLMBadJSON, LLMError
from .retrieval import select_passages
from .verify import verify_citations, verify_numbers

SYSTEM = """You are the red team on a small research desk. Your job is to BREAK the thesis, not to be
balanced. Give the strongest counterargument, concrete testable conditions under which the thesis is
wrong ("wrong_if"), and crowding/correlation concerns using the deterministic crowding stats provided.
Cite documents with verbatim passages where you can; uncited points are allowed but will be marked
speculative. Any number you write must appear in a cited passage or in the provided facts/stats.
Verdict: proceed, reduce_size, or reject. You do not size positions or place trades."""

_CIT = {"type": "object", "additionalProperties": False, "required": ["doc_id", "passage"],
        "properties": {"doc_id": {"type": "string"}, "passage": {"type": "string"}}}
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["verdict", "verdict_reason", "points"],
          "properties": {
              "verdict": {"type": "string", "enum": ["proceed", "reduce_size", "reject"]},
              "verdict_reason": {"type": "string"},
              "points": {"type": "array", "items": {
                  "type": "object", "additionalProperties": False, "required": ["kind", "text", "citations"],
                  "properties": {"kind": {"type": "string", "enum": ["counterargument", "wrong_if", "crowding"]},
                                 "text": {"type": "string"},
                                 "citations": {"type": "array", "items": _CIT}}}}}}


class _Cit(BaseModel):
    doc_id: str
    passage: str


class _Point(BaseModel):
    kind: Literal["counterargument", "wrong_if", "crowding"]
    text: str
    citations: list[_Cit] = Field(default_factory=list)


class RedTeamOutput(BaseModel):
    verdict: Literal["proceed", "reduce_size", "reject"]
    verdict_reason: str
    points: list[_Point] = Field(min_length=1)


class SameFamilyError(ValueError):
    pass


@dataclass
class RedTeamResult:
    status: str                      # ok | rejected | error
    verdict: str | None = None
    points: list[dict] = field(default_factory=list)
    review_id: str | None = None
    reasons: list[str] = field(default_factory=list)


class RedTeamAgent(Agent):
    role = "red_team"

    def __init__(self, llm, log, guard=None, analyst_family: str = "anthropic") -> None:
        if getattr(llm, "family", None) == analyst_family:
            raise SameFamilyError(f"red team must use a different model family than the analyst ({analyst_family})")
        super().__init__(llm, log, guard)

    def _thesis(self, thesis_id: str) -> dict:
        for e in reversed(self.log.replay(types=[EventType.THESIS_WRITTEN])):
            if e.payload.get("thesis_id") == thesis_id:
                return e.payload
        raise KeyError(f"no verified thesis with id {thesis_id}")

    def review(self, thesis_id: str, docs: list[Doc], as_of: datetime, facts: dict, crowding: dict,
               book_summary: str = "", budget_chars: int = 20_000) -> RedTeamResult:
        tp = self._thesis(thesis_id)
        th, ticker = tp["thesis"], tp["ticker"]
        mine = [d for d in docs if d.ticker == ticker]
        query = " ".join([th["summary"], th["variant_view"], *th["kill_criteria"],
                          "risk competition decline churn slowdown margin pressure"])
        passages = select_passages(mine, query, as_of, budget_chars)
        documents = [f"[{p.doc_id}] ({p.kind} {p.section}, known {p.known_time:%Y-%m-%d})\n{p.text}" for p in passages]
        q = (f"Thesis {thesis_id} (JSON): {json.dumps(th, sort_keys=True)}\nFacts: {json.dumps(facts, sort_keys=True)}"
             f"\nCrowding stats: {json.dumps(crowding, sort_keys=True, default=str)}\nBook: {book_summary}")
        out, note = None, ""
        for attempt in range(2):
            try:
                out = RedTeamOutput.model_validate(self._call(SYSTEM, documents, q + note, SCHEMA).data)
                break
            except (LLMBadJSON, ValidationError) as e:
                note = f"\n\nPrevious answer invalid ({str(e)[:200]}); return JSON matching the schema."
                if attempt == 1:
                    return RedTeamResult("error", reasons=[f"invalid output after retry: {str(e)[:200]}"])
            except LLMError as e:
                return RedTeamResult("error", reasons=[f"model error: {e}"])
        known = {**facts, **{k: v for k, v in crowding.items() if isinstance(v, (int, float))}}
        points = []
        for p in out.points:
            cits = [c.model_dump() for c in p.citations]
            if cits and verify_citations(cits, mine, as_of):
                status = "invalid citation"
            elif verify_numbers(p.text, cits, mine, known):
                status = "unsupported number"
            else:
                status = "verified" if cits else "speculative"
            points.append({"kind": p.kind, "text": p.text, "citations": cits, "status": status})
        usable = [p for p in points if p["kind"] == "counterargument" and p["status"] in ("verified", "speculative")]
        status = "ok" if usable else "rejected"
        rid = hashlib.sha256((thesis_id + out.model_dump_json()).encode()).hexdigest()[:16]
        now = datetime.now(UTC)
        self.log.append(Event(type=EventType.RED_TEAM_REVIEW, event_time=now, known_time=now, source=self.role,
                              payload={"review_id": rid, "thesis_id": thesis_id, "ticker": ticker,
                                       "verdict": out.verdict, "verdict_reason": out.verdict_reason,
                                       "status": status, "points": points, "model": self.llm.model,
                                       "family": getattr(self.llm, "family", "?"), "crowding": crowding}))
        reasons = [] if usable else ["no counterargument survived verification"]
        return RedTeamResult(status, out.verdict, points, rid, reasons)
