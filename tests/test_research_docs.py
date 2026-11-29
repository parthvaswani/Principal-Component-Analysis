"""Filings parsing, the persistent document store, retrieval, and GDELT headlines (all offline)."""
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from parallax.data.docstore import DocStore
from parallax.data.pit_store import Doc
from parallax.data.sources.filings import exhibit_99_1, html_to_text, split_10k_sections
from parallax.data.sources.gdelt import GdeltRateLimited, parse_artlist
from parallax.research.retrieval import select_passages

FX = Path(__file__).parent / "fixtures"
T = datetime(2026, 3, 1, tzinfo=UTC)

TENK = """<html><body><ix:header><div style="display:none">hidden xbrl junk 123456</div></ix:header>
<p>TABLE OF CONTENTS</p><p>Item 1. Business 4</p><p>Item 1A. Risk Factors 20</p>
<p>Item 7. Management's Discussion 50</p>
<p>PART I</p><h2>Item 1. Business</h2><p>We sell endpoint &amp; identity security as a subscription.</p>
<p>Our customers are mostly large enterprises.</p>
<h2>Item 1A. Risk Factors</h2><p>Competition is intense.</p><h2>Item 1B. Unresolved Staff Comments</h2><p>None.</p>
<h2>Item 7. Management&#8217;s Discussion and Analysis</h2><p>Revenue grew 29% year over year.</p>
<h2>Item 7A. Quantitative and Qualitative Disclosures</h2><p>Rates.</p><script>var x=1;</script></body></html>"""


def test_html_to_text_strips_tags_scripts_and_hidden_xbrl():
    t = html_to_text(TENK)
    assert "endpoint & identity security" in t and "var x" not in t and "hidden xbrl junk" not in t
    assert "Management’s Discussion" in t


def test_split_10k_sections_skips_table_of_contents():
    s = split_10k_sections(html_to_text(TENK))
    assert s["business"].startswith("Item 1. Business") and "subscription" in s["business"]
    assert "Risk Factors" not in s["business"]
    assert "Competition is intense." in s["risk_factors"] and "Unresolved" not in s["risk_factors"]
    assert "Revenue grew 29%" in s["mdna"] and "Rates." not in s["mdna"]


def test_exhibit_99_1_detection():
    names = ["crwd-20260304.htm", "crwd-ex99_1.htm", "ex-10.htm", "R1.htm"]
    assert exhibit_99_1(names) == "crwd-ex99_1.htm"
    assert exhibit_99_1(["q4pressrelease-exhibit991.htm"]) == "q4pressrelease-exhibit991.htm"
    assert exhibit_99_1(["a.htm", "b.htm"]) is None


def _doc(i, ticker="CRWD", kind="10-K", days=0, body="text"):
    return Doc(f"d{i}", ticker, kind, T + timedelta(days=days), body, section="business")


def test_docstore_persists_is_idempotent_and_point_in_time(tmp_path):
    s = DocStore(tmp_path)
    assert s.add([_doc(1), _doc(2, days=10)]) == 2
    assert s.add([_doc(1)]) == 0
    s2 = DocStore(tmp_path)                                         # restart
    assert [d.doc_id for d in s2.as_of("CRWD", T + timedelta(days=1))] == ["d1"]
    assert len(s2.as_of("CRWD", T + timedelta(days=11))) == 2
    assert s2.as_of("ZS", T + timedelta(days=11)) == []


def test_retrieval_ranks_relevant_and_respects_budget_and_time():
    docs = [Doc("a", "CRWD", "10-K", T, "Our endpoint subscription platform serves enterprises. " * 20,
                section="business"),
            Doc("b", "CRWD", "10-K", T, "Office leases are located in Austin, Texas. " * 20, section="properties"),
            Doc("c", "CRWD", "10-Q", T + timedelta(days=30), "Endpoint subscription revenue surged. " * 20,
                section="mdna")]
    picked = select_passages(docs, "endpoint subscription platform customers", T + timedelta(days=1), budget_chars=1500)
    assert picked and picked[0].doc_id == "a"
    assert all(p.doc_id != "c" for p in picked)                     # filed later: invisible
    assert sum(len(p.text) for p in picked) <= 1500
    later = select_passages(docs, "endpoint subscription platform customers", T + timedelta(days=1), budget_chars=1500)
    assert [(p.doc_id, p.text) for p in later] == [(p.doc_id, p.text) for p in picked]


def test_gdelt_parse_and_rate_limit_notice():
    rows = parse_artlist(json.loads(FX.joinpath("gdelt_crowdstrike.json").read_text()), "CRWD")
    assert rows and all(r.kind == "headline" and r.known_time.tzinfo for r in rows)
    assert all(r.doc_id.startswith("gdelt:") for r in rows)
    with pytest.raises(GdeltRateLimited):
        parse_artlist("Please limit requests to one every 5 seconds or contact ...", "CRWD")


def test_research_config_names_cover_every_basket_ticker():
    import yaml

    from parallax.data import universe
    cfg = yaml.safe_load((Path(__file__).parents[1] / "config" / "research.yaml").read_text())
    names = cfg["names"]
    assert all(isinstance(k, str) for k in names)                  # "ON" quoted, not a boolean
    assert set(universe.live_book()) | set(universe.basket("cybersecurity")) <= set(names)
    assert cfg["analyst"]["model"] == "claude-opus-5-5" and cfg["spend_guard"]["max_usd_per_day"] == 5.0


def test_gdelt_plain_text_error_is_a_query_error_and_short_names_unquoted():
    from parallax.data.sources.gdelt import GdeltQueryError, url
    with pytest.raises(GdeltQueryError):
        parse_artlist("The specified phrase is too short.", "AEVA")
    assert parse_artlist("", "AEVA") == []
    assert "%22Aeva%22" not in url("Aeva") and "%22Palo%20Alto%20Networks%22" in url("Palo Alto Networks")
