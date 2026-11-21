from __future__ import annotations

from .base import Agent
from .schemas import RedTeamReview, Thesis

SYSTEM = """You are the red team. Your job is to break this thesis, not to be balanced.
Find the strongest counterargument, the data that would prove it wrong, and any crowding or
correlation with common factor bets in AV/robotics/AI-semis. Return JSON matching RedTeamReview."""


class RedTeamAgent(Agent):
    role = "red_team"

    def review(self, thesis: Thesis, book_summary: str) -> RedTeamReview:
        raw = self._call(SYSTEM, f"Thesis:\n{thesis.model_dump_json(indent=2)}\n\nCurrent book:\n{book_summary}")
        return RedTeamReview.model_validate_json(raw)
