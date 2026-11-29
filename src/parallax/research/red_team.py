from __future__ import annotations

from .base import Agent
from .schemas import RedTeamReview, Thesis

SYSTEM = """You are the red team. Your job is to break this thesis, not to be balanced.
Find the strongest counterargument, the data that would prove it wrong, and any crowding or
correlation with common factor bets in AV/robotics/AI-semis/cybersecurity. Return JSON matching the schema."""

SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["thesis_ticker", "strongest_counterargument", "what_would_make_the_thesis_wrong",
                       "crowding_or_correlation_flags", "verdict"],
          "properties": {"thesis_ticker": {"type": "string"}, "strongest_counterargument": {"type": "string"},
                         "what_would_make_the_thesis_wrong": {"type": "array", "items": {"type": "string"}},
                         "crowding_or_correlation_flags": {"type": "array", "items": {"type": "string"}},
                         "verdict": {"type": "string", "enum": ["proceed", "reduce_size", "reject"]}}}


class RedTeamAgent(Agent):
    """Placeholder until Phase 8 (which runs it on a different model family)."""
    role = "red_team"

    def review(self, thesis: Thesis, book_summary: str) -> RedTeamReview:
        res = self._call(SYSTEM, [], f"Thesis:\n{thesis.model_dump_json(indent=2)}\n\nCurrent book:\n{book_summary}",
                         SCHEMA)
        return RedTeamReview.model_validate(res.data)
