"""Analyst agent with a FAKE LLM (no network, no cost)."""
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from parallax.core.event_log import InMemoryEventLog
from parallax.core.events import EventType
from parallax.data.pit_store import Doc
from parallax.research.analyst import AnalystAgent
from parallax.research.fi_note import write_fi_note
from parallax.research.llm import AnthropicClient, FakeLLM, LLMRefusal, SpendGuard, SpendLimit

AS_OF = datetime(2026, 6, 1, tzinfo=UTC)
DOCS = [Doc("sec:a:mdna", "CRWD", "10-Q", datetime(2026, 5, 30, tzinfo=UTC),
            "Ending ARR grew to $4,234.5 million, up 22% year over year. Net new ARR accelerated.", section="mdna"),
        Doc("sec:b:business", "CRWD", "10-K", datetime(2026, 3, 10, tzinfo=UTC),
            "The Falcon platform delivers endpoint protection, identity protection and cloud security "
            "to enterprises on a subscription basis.", section="business")]


def thesis(passage="Ending ARR grew to $4,234.5 million, up 22% year over year", summary="ARR up 22%."):
    return {"decision": "thesis", "no_thesis_reason": "", "thesis": {
        "ticker": "CRWD", "direction": "long", "summary": summary, "variant_view": "Platform consolidation.",
        "catalysts": ["next 10-Q"], "kill_criteria": ["net new ARR declines"], "horizon_days": 120,
        "citations": [{"doc_id": "sec:a:mdna", "passage": passage}]}}


def agent(responses, tmp_path, **kw):
    log = InMemoryEventLog()
    guard = SpendGuard(tmp_path / "spend.jsonl", max_calls_per_day=kw.get("calls", 20), max_usd_per_day=5.0)
    return AnalystAgent(FakeLLM(responses), log, guard), log


def test_valid_thesis_passes_and_is_logged(tmp_path):
    a, log = agent([thesis()], tmp_path)
    r = a.write_thesis("CRWD", DOCS, AS_OF, facts={"revenue_growth": 0.25})
    assert r.status == "ok" and r.thesis.direction == "long" and r.thesis_id
    types = [e.type for e in log.replay()]
    assert EventType.AGENT_CALL in types and EventType.THESIS_WRITTEN in types
    call = next(e for e in log.replay() if e.type is EventType.AGENT_CALL)
    assert call.payload["model"] == "fake-model" and len(call.payload["prompt_sha256"]) == 64


def test_fabricated_citation_rejected_and_logged(tmp_path):
    a, log = agent([thesis(passage="Ending ARR grew to $9 billion, up 90%")], tmp_path)
    r = a.write_thesis("CRWD", DOCS, AS_OF, facts={})
    assert r.status == "rejected" and any("verbatim" in x for x in r.reasons)
    assert any(e.type is EventType.THESIS_REJECTED for e in log.replay())
    assert not any(e.type is EventType.THESIS_WRITTEN for e in log.replay())


def test_unsupported_number_rejected(tmp_path):
    a, _ = agent([thesis(summary="Margins will expand to 40%.")], tmp_path)
    r = a.write_thesis("CRWD", DOCS, AS_OF, facts={})
    assert r.status == "rejected" and any("40%" in x for x in r.reasons)


def test_no_thesis_is_a_valid_answer(tmp_path):
    a, log = agent([{"decision": "no_thesis", "no_thesis_reason": "evidence is thin", "thesis": None}], tmp_path)
    r = a.write_thesis("CRWD", DOCS, AS_OF, facts={})
    assert r.status == "no_thesis" and r.thesis is None and "thin" in r.reasons[0]


def test_malformed_output_retried_once_then_fails(tmp_path):
    a, _ = agent(["{not json", thesis()], tmp_path)
    assert a.write_thesis("CRWD", DOCS, AS_OF, facts={}).status == "ok"
    b, _ = agent(["{not json", "{still not json"], tmp_path / "b")
    r = b.write_thesis("CRWD", DOCS, AS_OF, facts={})
    assert r.status == "error" and "invalid" in r.reasons[0].lower()


def test_refusal_fails_cleanly(tmp_path):
    a, _ = agent([LLMRefusal("cyber")], tmp_path)
    r = a.write_thesis("CRWD", DOCS, AS_OF, facts={})
    assert r.status == "error" and "refus" in r.reasons[0].lower()


def test_spend_guard_blocks_calls(tmp_path):
    a, _ = agent([thesis(), thesis()], tmp_path, calls=1)
    assert a.write_thesis("CRWD", DOCS, AS_OF, facts={}).status == "ok"
    with pytest.raises(SpendLimit):
        a.write_thesis("CRWD", DOCS, AS_OF, facts={})


def test_documents_known_after_as_of_are_not_sent(tmp_path):
    later = Doc("sec:z", "CRWD", "8-K", datetime(2026, 7, 1, tzinfo=UTC), "Future guidance of $9,999 million.")
    fake = FakeLLM([thesis()])
    a = AnalystAgent(fake, InMemoryEventLog(), SpendGuard(tmp_path / "s.jsonl", 20, 5.0))
    a.write_thesis("CRWD", [*DOCS, later], AS_OF, facts={})
    assert "9,999" not in "".join(fake.calls[0]["documents"])


def test_service_profile_requires_cited_categories(tmp_path):
    ok = {"categories": ["endpoint_xdr", "identity"], "revenue_model": "subscription",
          "customer_segments": ["enterprise"], "investment_relevance": "Consolidation platform.",
          "evidence": [{"category": "endpoint_xdr", "doc_id": "sec:b:business",
                        "passage": "The Falcon platform delivers endpoint protection"},
                       {"category": "identity", "doc_id": "sec:b:business", "passage": "identity protection"}]}
    a, _ = agent([ok], tmp_path)
    r = a.service_profile("CRWD", DOCS, AS_OF)
    assert r.status == "ok" and set(r.profile.categories) == {"endpoint_xdr", "identity"}
    uncited = {**ok, "categories": ["endpoint_xdr", "email_security"]}       # valid category, no evidence
    b, _ = agent([uncited], tmp_path / "b")
    assert b.service_profile("CRWD", DOCS, AS_OF).status == "rejected"
    bad_cat = {**ok, "categories": ["blockchain"]}
    c, _ = agent([bad_cat, bad_cat], tmp_path / "c")
    assert c.service_profile("CRWD", DOCS, AS_OF).status == "error"


def test_fi_note_numbers_must_come_from_facts(tmp_path):
    facts = {"fly_2s5s10s_bp": -15.0, "fly_2s5s10s_z": 0.21}
    good = {"title": "2s5s10s", "summary": "Fly at -15bp, z 0.21: nothing notable.", "observations": [], "risks": []}
    bad = {**good, "summary": "Fly at -25bp."}
    log = InMemoryEventLog()
    g = SpendGuard(tmp_path / "s.jsonl", 20, 5.0)
    assert write_fi_note(FakeLLM([good]), log, g, facts).status == "ok"
    assert write_fi_note(FakeLLM([bad]), log, g, facts).status == "rejected"


# ---------------------------------------------------------------- Anthropic client request shape (mock SDK)
class _MockSDK:
    def __init__(self, text, stop="end_turn", model="claude-opus-5-5"):
        self.kw = None
        usage = SimpleNamespace(input_tokens=1000, output_tokens=500, cache_creation_input_tokens=10000,
                                cache_read_input_tokens=0)
        resp = SimpleNamespace(content=[SimpleNamespace(type="thinking", thinking=""),
                                        SimpleNamespace(type="text", text=text)],
                               stop_reason=stop, stop_details=SimpleNamespace(category="cyber"), model=model,
                               usage=usage)

        def create(**kw):
            self.kw = kw
            return resp
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=create))


def test_anthropic_client_request_and_cost():
    sdk = _MockSDK(json.dumps({"a": 1}))
    c = AnthropicClient("claude-opus-5-5", effort="high", fallbacks=True, client=sdk)
    r = c.complete_json("sys", ["DOC TEXT"], "question?", {"type": "object"})
    kw = sdk.kw
    assert kw["model"] == "claude-opus-5-5" and kw["output_config"]["effort"] == "high"
    assert kw["output_config"]["format"] == {"type": "json_schema", "schema": {"type": "object"}}
    assert kw["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in kw["betas"]
    assert "thinking" not in kw                                     # always on for Opus 5.5: omitted
    blocks = kw["messages"][0]["content"]
    assert blocks[0]["text"] == "DOC TEXT" and blocks[0]["cache_control"] == {"type": "ephemeral"}
    assert blocks[-1]["text"] == "question?" and "cache_control" not in blocks[-1]
    assert r.data == {"a": 1} and r.model == "claude-opus-5-5"
    # $4/M input, $20/M output, cache write 1.25x input
    assert r.cost_usd == pytest.approx(1000 * 4e-6 + 500 * 20e-6 + 10000 * 4e-6 * 1.25)


def test_anthropic_client_raises_on_refusal():
    c = AnthropicClient("claude-opus-5-5", client=_MockSDK("", stop="refusal"))
    with pytest.raises(LLMRefusal):
        c.complete_json("sys", [], "q", {"type": "object"})
