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


Category = Literal["endpoint_xdr", "network_firewall_sase", "identity", "cloud_cnapp", "secops_siem",
                   "vulnerability_management", "data_security", "email_security", "consumer", "other"]


class Evidence(BaseModel):
    category: Category
    doc_id: str
    passage: str = Field(min_length=10)


class ServiceProfile(BaseModel):
    """What a company sells, each category backed by a verbatim citation."""
    categories: list[Category] = Field(min_length=1)
    revenue_model: Literal["subscription", "hardware_plus_subscription", "usage_based", "services", "mixed",
                           "unclear"]
    customer_segments: list[Literal["enterprise", "mid_market", "smb", "consumer", "government"]]
    investment_relevance: str          # why the service mix matters for the investment case
    evidence: list[Evidence] = Field(min_length=1)


class FINote(BaseModel):
    title: str
    summary: str
    observations: list[str]
    risks: list[str]


def _obj(props: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": props, "required": required or list(props), "additionalProperties": False}


_S, _I = {"type": "string"}, {"type": "integer"}
_ARR_S = {"type": "array", "items": _S}
_CIT = _obj({"doc_id": _S, "passage": _S})

THESIS_SCHEMA = _obj({
    "decision": {"type": "string", "enum": ["thesis", "no_thesis"]},
    "no_thesis_reason": _S,
    "thesis": _obj({"ticker": _S, "direction": {"type": "string", "enum": ["long", "short"]}, "summary": _S,
                    "variant_view": _S, "catalysts": _ARR_S, "kill_criteria": _ARR_S, "horizon_days": _I,
                    "citations": {"type": "array", "items": _CIT}}),
})
PROFILE_SCHEMA = _obj({
    "categories": {"type": "array", "items": {"type": "string", "enum": list(Category.__args__)}},
    "revenue_model": {"type": "string", "enum": ["subscription", "hardware_plus_subscription", "usage_based",
                                                 "services", "mixed", "unclear"]},
    "customer_segments": {"type": "array", "items": {"type": "string", "enum": [
        "enterprise", "mid_market", "smb", "consumer", "government"]}},
    "investment_relevance": _S,
    "evidence": {"type": "array", "items": _obj({"category": {"type": "string", "enum": list(Category.__args__)},
                                                  "doc_id": _S, "passage": _S})},
})
FI_NOTE_SCHEMA = _obj({"title": _S, "summary": _S, "observations": _ARR_S, "risks": _ARR_S})
