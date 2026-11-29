"""Sector analyst agent. It argues; deterministic code checks; the PM decides.

Flow: documents known at as_of -> BM25 passages within a budget -> Claude with a JSON schema ->
pydantic validation (one retry on malformed output) -> citation + number verifiers -> logged as
THESIS_WRITTEN or THESIS_REJECTED. Headlines are never sent as evidence.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime

from pydantic import ValidationError

from parallax.core.events import Event, EventType
from parallax.data.pit_store import Doc

from .base import Agent
from .llm import LLMBadJSON, LLMError
from .retrieval import Passage, select_passages
from .schemas import PROFILE_SCHEMA, THESIS_SCHEMA, ServiceProfile, Thesis
from .verify import verify_citations, verify_numbers

SYSTEM = """You are a sector analyst on a single-PM long/short equity research desk (physical AI,
autonomous vehicles, cybersecurity). Rules:
- Use ONLY the provided documents and the deterministic facts. Never use remembered numbers or events.
- Every claim needs a citation: the document id in brackets plus a passage copied VERBATIM from it.
- Any number you write must appear in a cited passage or in the facts. Prefer quoting to restating.
- State the variant view (what the market may be missing) and pre-commit concrete kill criteria.
- If the evidence is thin or mixed, return decision "no_thesis" with the reason. That is a good answer.
- You write research for a human PM. You do not recommend position sizes and you never place trades."""

SYSTEM_PROFILE = """You classify what a cybersecurity company SELLS, using only the provided filings.
- Choose categories from the allowed list; each category needs at least one verbatim evidence passage.
- revenue_model and customer_segments must be supported by the documents; use "unclear" if not.
- investment_relevance: 2-4 sentences on why this service mix matters for the investment case
  (e.g. consolidation, platform breadth, exposure to budget cuts). Any number must be in a cited passage.
- Never use remembered facts."""

QUERY_THESIS = ("revenue growth guidance customers competition margin subscription annual recurring ARR "
                "net retention platform demand risk outlook backlog pricing autonomous vehicle robotaxi")
QUERY_PROFILE = ("platform products endpoint identity cloud network firewall SASE security operations SIEM "
                 "vulnerability data email consumer subscription customers enterprise government services")


@dataclass
class AnalystResult:
    status: str                        # ok | rejected | no_thesis | error
    reasons: list[str] = field(default_factory=list)
    thesis: Thesis | None = None
    profile: ServiceProfile | None = None
    thesis_id: str | None = None
    passages: list[Passage] = field(default_factory=list)
    cost_usd: float = 0.0


def _format(p: Passage) -> str:
    return f"[{p.doc_id}] ({p.kind} {p.section}, known {p.known_time:%Y-%m-%d})\n{p.text}"


class AnalystAgent(Agent):
    role = "analyst"

    def _ask(self, system, passages, question, schema, model_cls, unwrap=None):
        docs = [_format(p) for p in passages]
        note, cost = "", 0.0
        for attempt in range(2):
            try:
                res = self._call(system, docs, question + note, schema)
                cost += res.cost_usd
                data = unwrap(res.data) if unwrap else res.data
                return (data if data is None else model_cls.model_validate(data)), res.data, cost, None
            except (LLMBadJSON, ValidationError) as e:
                note = f"\n\nYour previous answer was invalid ({str(e)[:300]}). Return JSON matching the schema."
                if attempt == 1:
                    return None, None, cost, f"invalid output after retry: {str(e)[:200]}"
            except LLMError as e:
                return None, None, cost, f"model error: {e}"
        return None, None, cost, "unreachable"

    def write_thesis(self, ticker: str, docs: list[Doc], as_of: datetime, facts: dict,
                     budget_chars: int = 120_000) -> AnalystResult:
        mine = [d for d in docs if d.ticker == ticker]
        passages = select_passages(mine, QUERY_THESIS, as_of, budget_chars)
        q = (f"Ticker: {ticker}\nAs of: {as_of.isoformat()}\nDeterministic facts (JSON): "
             f"{json.dumps(facts, sort_keys=True, default=str)}\n\nWrite a thesis or return no_thesis.")

        def unwrap(d):
            return d.get("thesis") if d.get("decision") == "thesis" else None
        thesis, raw, cost, err = self._ask(SYSTEM, passages, q, THESIS_SCHEMA, Thesis, unwrap)
        if err:
            return AnalystResult("error", [err], passages=passages, cost_usd=cost)
        if thesis is None:
            return AnalystResult("no_thesis", [raw.get("no_thesis_reason") or "no reason given"], passages=passages,
                                 cost_usd=cost)
        errs = []
        if thesis.ticker.upper() != ticker.upper():
            errs.append(f"thesis is about {thesis.ticker}, not {ticker}")
        errs += verify_citations(thesis.citations, mine, as_of)
        prose = " ".join([thesis.summary, thesis.variant_view, *thesis.catalysts, *thesis.kill_criteria])
        errs += verify_numbers(prose, thesis.citations, mine, facts)
        now = datetime.now(UTC)
        if errs:
            self.log.append(Event(type=EventType.THESIS_REJECTED, event_time=now, known_time=now, source=self.role,
                                  payload={"ticker": ticker, "as_of": as_of.isoformat(), "reasons": errs,
                                           "thesis": thesis.model_dump()}))
            return AnalystResult("rejected", errs, thesis, passages=passages, cost_usd=cost)
        tid = hashlib.sha256((thesis.model_dump_json() + as_of.isoformat()).encode()).hexdigest()[:16]
        self.log.append(Event(type=EventType.THESIS_WRITTEN, event_time=now, known_time=now, source=self.role,
                              payload={"thesis_id": tid, "ticker": ticker, "as_of": as_of.isoformat(),
                                       "model": self.llm.model, "facts": facts, "thesis": thesis.model_dump(),
                                       "passages": [p.doc_id for p in passages]}))
        return AnalystResult("ok", [], thesis, thesis_id=tid, passages=passages, cost_usd=cost)

    def service_profile(self, ticker: str, docs: list[Doc], as_of: datetime, facts: dict | None = None,
                        budget_chars: int = 80_000) -> AnalystResult:
        mine = [d for d in docs if d.ticker == ticker]
        passages = select_passages(mine, QUERY_PROFILE, as_of, budget_chars)
        q = f"Ticker: {ticker}\nAs of: {as_of.isoformat()}\nClassify what this company sells."
        prof, _, cost, err = self._ask(SYSTEM_PROFILE, passages, q, PROFILE_SCHEMA, ServiceProfile)
        if err:
            return AnalystResult("error", [err], passages=passages, cost_usd=cost)
        errs = verify_citations(prof.evidence, mine, as_of)
        good = {e.category for e in prof.evidence if not verify_citations([e], mine, as_of)}
        errs += [f"category {c!r} has no verified evidence" for c in prof.categories if c not in good]
        errs += verify_numbers(prof.investment_relevance, prof.evidence, mine, facts or {})
        return AnalystResult("rejected" if errs else "ok", errs, profile=prof, passages=passages, cost_usd=cost)

    @staticmethod
    def _verify_citations(thesis: Thesis, docs: list[Doc]) -> None:
        """Legacy helper: raise if any citation is not verbatim in the given docs."""
        errs = verify_citations(thesis.citations, docs, datetime.max.replace(tzinfo=UTC))
        if errs:
            raise ValueError("fabricated citation: " + "; ".join(errs))
