from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    doc_id: str
    passage: str = Field(min_length=10)     # verbatim text from the source doc


class Thesis(BaseModel):
    ticker: str
    direction: Literal["long", "short"]
    summary: str
    variant_view: str                         # what do we believe that the market doesn't?
    catalysts: list[str] = Field(min_length=1)
    kill_criteria: list[str] = Field(min_length=1)   # pre-committed reasons to exit
    horizon_days: int = Field(gt=0)
    citations: list[Citation] = Field(min_length=1)  # no sources, no thesis
    # NOTE: no 'confidence' field on purpose. LLM self-reported confidence is not calibrated.


class RedTeamReview(BaseModel):
    thesis_ticker: str
    strongest_counterargument: str
    what_would_make_the_thesis_wrong: list[str]
    crowding_or_correlation_flags: list[str]
    verdict: Literal["proceed", "reduce_size", "reject"]
