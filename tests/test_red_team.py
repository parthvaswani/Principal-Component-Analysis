"""Red team (different model family), crowding stats, and the review -> ticket flow."""
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from equity_helpers import after_close, business_days, price_rows, prices_from_returns

from parallax.core.event_log import InMemoryEventLog
from parallax.core.events import Event, EventType
from parallax.data.pit_store import Doc
from parallax.data.series_store import SeriesStore
from parallax.pm.journal import override_red_team
from parallax.pm.tickets import propose_ticket
from parallax.research.crowding import crowding_stats
from parallax.research.llm import FakeLLM, OllamaClient, SpendGuard
from parallax.research.red_team import RedTeamAgent, SameFamilyError
from parallax.risk.engine import RiskEngine
from parallax.risk.killswitch import KillSwitch
from parallax.risk.limits import Limits
from parallax.risk.types import Portfolio, RedTeamStatus, TradeTicket

AS_OF = datetime(2026, 6, 1, tzinfo=UTC)
DOCS = [Doc("sec:a:mdna", "CRWD", "10-Q", datetime(2026, 5, 30, tzinfo=UTC),
            "Ending ARR grew to $4,234.5 million, up 22% year over year. Churn increased in SMB.", section="mdna")]
THESIS = {"ticker": "CRWD", "direction": "long", "summary": "ARR up 22%.", "variant_view": "v",
          "catalysts": ["c"], "kill_criteria": ["k"], "horizon_days": 90,
          "citations": [{"doc_id": "sec:a:mdna", "passage": "Ending ARR grew to $4,234.5 million, up 22%"}]}
LIMITS = Limits(max_single_name_pct=0.08, max_gross_pct=1.5, max_net_pct_abs=0.2, max_daily_loss_pct=0.02,
                dd_soft_pct=0.05, dd_hard_pct=0.075, soft_gross_multiplier=0.5, red_team_required_above_pct=0.03,
                max_adv_participation=0.05)


def _log_with_thesis():
    log = InMemoryEventLog()
    log.append(Event(type=EventType.THESIS_WRITTEN, event_time=AS_OF, known_time=AS_OF, source="analyst",
                     payload={"thesis_id": "t1", "ticker": "CRWD", "as_of": AS_OF.isoformat(), "thesis": THESIS}))
    return log


def review(verdict="reduce_size", points=None):
    return {"verdict": verdict, "verdict_reason": "growth is decelerating in SMB",
            "points": points or [
                {"kind": "counterargument", "text": "SMB churn is rising.",
                 "citations": [{"doc_id": "sec:a:mdna", "passage": "Churn increased in SMB."}]},
                {"kind": "wrong_if", "text": "Net new ARR falls for two quarters.", "citations": []}]}


class _Fam(FakeLLM):
    def __init__(self, responses, family):
        super().__init__(responses)
        self.family = family


def agent(responses, tmp_path, family="ollama"):
    log = _log_with_thesis()
    return RedTeamAgent(_Fam(responses, family), log, SpendGuard(tmp_path / "s.jsonl", 20, 5.0),
                        analyst_family="anthropic"), log


# ---------------------------------------------------------------- family separation
def test_same_family_red_team_refuses_to_run(tmp_path):
    with pytest.raises(SameFamilyError):
        agent([review()], tmp_path, family="anthropic")


def test_ollama_client_family_and_request(tmp_path):
    seen = {}

    def chat(**kw):
        seen.update(kw)
        return SimpleNamespace(message=SimpleNamespace(content='{"a": 1}'), done_reason="stop", model=kw["model"],
                               prompt_eval_count=100, eval_count=20)
    c = OllamaClient("some-model", client=SimpleNamespace(chat=chat))
    r = c.complete_json("sys", ["DOC"], "q?", {"type": "object"})
    assert c.family == "ollama" and r.data == {"a": 1} and r.cost_usd == 0.0
    assert seen["format"] == {"type": "object"} and seen["stream"] is False
    assert seen["options"]["temperature"] == 0 and seen["messages"][0]["role"] == "system"
    assert "DOC" in seen["messages"][1]["content"] and "q?" in seen["messages"][1]["content"]


# ---------------------------------------------------------------- review verification
def test_review_verifies_points_and_labels_speculative(tmp_path):
    a, log = agent([review()], tmp_path)
    r = a.review("t1", DOCS, AS_OF, facts={}, crowding={})
    assert r.status == "ok" and r.verdict == "reduce_size"
    st = {p["kind"]: p["status"] for p in r.points}
    assert st == {"counterargument": "verified", "wrong_if": "speculative"}
    (ev,) = log.replay(types=[EventType.RED_TEAM_REVIEW])
    assert ev.payload["thesis_id"] == "t1" and ev.payload["family"] == "ollama"


def test_fabricated_or_numberless_points_are_excluded(tmp_path):
    pts = [{"kind": "counterargument", "text": "ARR shrank 40%.",
            "citations": [{"doc_id": "sec:a:mdna", "passage": "Churn increased in SMB."}]},
           {"kind": "counterargument", "text": "Churn is up.",
            "citations": [{"doc_id": "sec:a:mdna", "passage": "ARR collapsed to nothing at all"}]}]
    a, _ = agent([review(points=pts)], tmp_path)
    r = a.review("t1", DOCS, AS_OF, facts={}, crowding={})
    assert [p["status"] for p in r.points] == ["unsupported number", "invalid citation"]
    assert r.status == "rejected"                     # no usable counterargument survived


def test_unknown_thesis_id(tmp_path):
    a, _ = agent([review()], tmp_path)
    with pytest.raises(KeyError):
        a.review("nope", DOCS, AS_OF, facts={}, crowding={})


# ---------------------------------------------------------------- crowding (deterministic, PIT)
def test_crowding_stats_detects_correlated_position(tmp_path):
    rng = np.random.default_rng(0)
    f = rng.standard_normal(300) * 0.02
    R = np.column_stack([f + rng.standard_normal(300) * 0.002, f + rng.standard_normal(300) * 0.002,
                         rng.standard_normal(300) * 0.02])
    days = business_days(301)
    s = SeriesStore(tmp_path)
    s.append("prices_yf", price_rows(prices_from_returns(R), ["AAA", "BBB", "CCC"], days), source="t",
             retrieved_at=after_close(days[-1]))
    book = Portfolio(cash=10_000, positions={"BBB": 10, "CCC": 10}, prices={"BBB": 50.0, "CCC": 50.0})
    c = crowding_stats(s, "AAA", book, after_close(days[-1]), basket=["AAA", "BBB", "CCC"], window=60)
    assert c["corr_BBB"] > 0.9 and abs(c["corr_CCC"]) < 0.4 and c["max_abs_corr"] == c["corr_BBB"]
    s.append("prices_yf", price_rows(prices_from_returns(R) * 3, ["AAA", "BBB", "CCC"],
                                     [d.replace(year=d.year + 10) for d in days]), source="t",
             retrieved_at=after_close(days[-1]))
    assert crowding_stats(s, "AAA", book, after_close(days[-1]), basket=["AAA", "BBB", "CCC"], window=60) == c


# ---------------------------------------------------------------- reviews -> tickets
def _engine(tmp_path):
    return RiskEngine(LIMITS, KillSwitch(tmp_path / "KILL"))


def _pf():
    return Portfolio(cash=15_000.0, high_water_mark=15_000.0, day_start_nav=15_000.0)


def big():                                              # 5% NAV: needs a red-team review
    return TradeTicket("CRWD", "buy", 2, 375.0, thesis_id="t1", as_of=AS_OF)


def test_engine_uses_review_status_not_a_checkbox(tmp_path):
    e = _engine(tmp_path)
    assert not e.check(big(), _pf(), red_team=None).approved
    assert e.check(big(), _pf(), red_team=RedTeamStatus("proceed")).approved
    d = e.check(big(), _pf(), red_team=RedTeamStatus("reject"))
    assert not d.approved and any("override" in r for r in d.reasons)
    assert e.check(big(), _pf(), red_team=RedTeamStatus("reject", overridden=True)).approved


def test_propose_ticket_derives_review_from_log_and_overrides_need_reasons(tmp_path):
    e, log = _engine(tmp_path), _log_with_thesis()
    assert not propose_ticket(big(), e, _pf(), log).approved            # no review yet
    log.append(Event(type=EventType.RED_TEAM_REVIEW, event_time=AS_OF, known_time=AS_OF, source="red_team",
                     payload={"review_id": "r1", "thesis_id": "t1", "verdict": "reject", "status": "ok"}))
    assert not propose_ticket(big(), e, _pf(), log).approved
    with pytest.raises(ValueError):
        override_red_team(log, "t1", "CRWD", "  ")
    override_red_team(log, "t1", "CRWD", "Red team's churn point is SMB-only; enterprise is 90% of ARR.")
    assert propose_ticket(big(), e, _pf(), log).approved
    # a checkbox claim on the ticket is ignored once reviews are looked up
    assert not propose_ticket(TradeTicket("ZS", "buy", 2, 375.0, thesis_id="t9", red_team_done=True, as_of=AS_OF),
                              e, _pf(), log).approved


def test_rejected_review_does_not_count_as_done(tmp_path):
    e, log = _engine(tmp_path), _log_with_thesis()
    log.append(Event(type=EventType.RED_TEAM_REVIEW, event_time=AS_OF, known_time=AS_OF, source="red_team",
                     payload={"review_id": "r1", "thesis_id": "t1", "verdict": "proceed", "status": "rejected"}))
    assert not propose_ticket(big(), e, _pf(), log).approved


def test_small_tickets_unaffected(tmp_path):
    e, log = _engine(tmp_path), _log_with_thesis()
    assert propose_ticket(TradeTicket("CRWD", "buy", 1, 375.0, thesis_id="t1", as_of=AS_OF), e, _pf(), log).approved


def test_book_crowding_includes_pc1_beta_and_gross_share(tmp_path):
    rng = np.random.default_rng(1)
    R = rng.standard_normal((200, 4)) * 0.02 + rng.standard_normal((200, 1)) * 0.02
    days = business_days(201)
    s = SeriesStore(tmp_path)
    s.append("prices_yf", price_rows(prices_from_returns(R), ["A", "B", "C", "D"], days), source="t",
             retrieved_at=after_close(days[-1]))
    book = Portfolio(cash=10_000, positions={"B": 20}, prices={"B": 50.0})
    c = crowding_stats(s, "A", book, after_close(days[-1]), basket=["A", "B", "C", "D"], window=60,
                       ticket_notional=500.0)
    assert np.isfinite(c["pc1_beta"]) and 0 < c["gross_share_after"] < 1
    assert pl.DataFrame([c]).height == 1
