"""Deterministic verifiers: citations (verbatim, known docs, point-in-time, no headlines) and numbers."""
from datetime import UTC, datetime

import pytest

from parallax.data.pit_store import Doc
from parallax.research.verify import extract_numbers, verify_citations, verify_numbers

T0 = datetime(2026, 6, 1, tzinfo=UTC)
DOCS = [
    Doc("sec:a:mdna", "CRWD", "10-Q", datetime(2026, 5, 30, tzinfo=UTC),
        "Ending ARR grew to $4,234.5 million,   up 22% year over year.\nSubscription gross margin was 78%."),
    Doc("sec:b:business", "CRWD", "10-K", datetime(2026, 3, 10, tzinfo=UTC),
        "The Falcon platform delivers endpoint protection, identity protection and cloud security."),
    Doc("sec:c:future", "CRWD", "8-K", datetime(2026, 7, 1, tzinfo=UTC), "Guidance raised to $5,000 million of ARR."),
    Doc("gdelt:x", "CRWD", "headline", datetime(2026, 5, 31, tzinfo=UTC),
        "CrowdStrike shares jump after strong quarter"),
]


def cite(doc_id, passage):
    return {"doc_id": doc_id, "passage": passage}


# ---------------------------------------------------------------- citations
def test_verbatim_citation_passes_with_whitespace_normalised():
    assert verify_citations([cite("sec:a:mdna", "Ending ARR grew to $4,234.5 million, up 22%")], DOCS, T0) == []


def test_fabricated_passage_rejected():
    errs = verify_citations([cite("sec:a:mdna", "Ending ARR grew to $5 billion")], DOCS, T0)
    assert errs and "not found verbatim" in errs[0]


def test_unknown_doc_rejected():
    assert "unknown document" in verify_citations([cite("sec:zzz", "anything at all here")], DOCS, T0)[0]


def test_future_document_rejected_even_if_quote_is_real():
    errs = verify_citations([cite("sec:c:future", "Guidance raised to $5,000 million")], DOCS, T0)
    assert errs and "after the as-of" in errs[0]


def test_headlines_are_never_citable():
    errs = verify_citations([cite("gdelt:x", "CrowdStrike shares jump after strong quarter")], DOCS, T0)
    assert errs and "headline" in errs[0]


# ---------------------------------------------------------------- numbers
def test_extract_numbers_units_and_ignores():
    nums = {(n.raw, n.base) for n in extract_numbers(
        "ARR of $1.2bn grew 31% in fiscal 2025 (Item 1A, 10-K, Q3) with 3 catalysts and 4.5x EV/S and 2,500 customers")}
    assert ("$1.2bn", 1.2e9) in nums and ("31%", 31.0) in nums and ("4.5x", 4.5) in nums
    assert ("2,500", 2500.0) in nums
    raws = {r for r, _ in nums}
    assert not raws & {"2025", "1", "10", "3"}


def test_number_supported_by_cited_passage_with_rounding():
    ok = verify_numbers("ARR reached about $4.2bn, growing 22%.", [cite("sec:a:mdna", "x")], DOCS, facts={})
    assert ok == []


def test_number_supported_by_deterministic_facts():
    assert verify_numbers("Revenue grew 31% and trades at 12.4x sales.", [], DOCS,
                          facts={"revenue_growth": 0.3127, "ev_sales": 12.38}) == []


def test_unsupported_number_rejected():
    errs = verify_numbers("Margins doubled to 45%.", [cite("sec:a:mdna", "x")], DOCS, facts={"revenue_growth": 0.31})
    assert errs and "45%" in errs[0]


def test_numbers_only_count_from_cited_docs_not_all_docs():
    # 78% is in sec:a but the thesis only cites sec:b, and it's not in facts
    errs = verify_numbers("Subscription margin is 78%.", [cite("sec:b:business", "x")], DOCS, facts={})
    assert errs


@pytest.mark.parametrize("claim", ["$4.3bn", "23%"])
def test_rounding_must_be_honest(claim):
    # $4,234.5m rounds to $4.2bn, not $4.3bn; 22% is not 23%
    assert verify_numbers(f"ARR {claim}.", [cite("sec:a:mdna", "x")], DOCS, facts={})
