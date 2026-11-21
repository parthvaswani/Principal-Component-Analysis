from __future__ import annotations

from parallax.data.pit_store import Doc

from .base import Agent
from .schemas import Thesis

SYSTEM = """You are a sector analyst on a fundamental long/short equity pod covering physical AI
and autonomous vehicles. Rules:
- Use ONLY the provided documents and structured facts. Never use remembered numbers.
- Every claim needs a citation: doc_id plus a verbatim passage.
- State the variant view (what the market is missing) and pre-commit kill criteria.
- If the evidence is thin, say so. Returning no thesis is a valid answer.
Return JSON matching the Thesis schema, or {"no_thesis": "<reason>"}."""


class AnalystAgent(Agent):
    role = "analyst"

    def write_thesis(self, ticker: str, docs: list[Doc], facts: dict) -> Thesis | None:
        body = "\n\n".join(f"[{d.doc_id}] ({d.kind}, known {d.known_time:%Y-%m-%d})\n{d.body[:6000]}"
                           for d in docs)
        raw = self._call(SYSTEM, f"Ticker: {ticker}\nFacts: {facts}\n\nDocuments:\n{body}")
        if '"no_thesis"' in raw:
            return None
        thesis = Thesis.model_validate_json(raw)
        self._verify_citations(thesis, docs)
        return thesis

    @staticmethod
    def _verify_citations(thesis: Thesis, docs: list[Doc]) -> None:
        by_id = {d.doc_id: d.body for d in docs}
        for c in thesis.citations:
            if c.passage not in by_id.get(c.doc_id, ""):
                raise ValueError(f"fabricated citation: {c.doc_id}")
