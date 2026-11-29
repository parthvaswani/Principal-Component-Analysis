"""Phase 9: book editor, P&L attribution, ticket queue, decision journal, morning brief."""
from datetime import date, timedelta

import numpy as np
import pytest
from equity_helpers import after_close, business_days, price_rows, prices_from_returns

from parallax.core.event_log import InMemoryEventLog
from parallax.core.events import Event, EventType
from parallax.data.docstore import DocStore
from parallax.data.pit_store import Doc
from parallax.data.series_store import SeriesStore
from parallax.pm.attribution import pnl_attribution
from parallax.pm.book import book_diff, load_book, save_book, update_book
from parallax.pm.journal import decision, outcome_review
from parallax.pm.morning_brief import BriefContext, build
from parallax.pm.queue import TicketQueue
from parallax.risk.engine import RiskEngine
from parallax.risk.killswitch import KillSwitch
from parallax.risk.limits import Limits
from parallax.risk.types import Portfolio

LIMITS = Limits(max_single_name_pct=0.08, max_gross_pct=1.5, max_net_pct_abs=0.2, max_daily_loss_pct=0.02,
                dd_soft_pct=0.05, dd_hard_pct=0.075, soft_gross_multiplier=0.5, red_team_required_above_pct=0.03,
                max_adv_participation=0.05)
NAMES = ["AAA", "BBB", "CCC", "DDD"]
DAYS = business_days(301, start=date(2025, 6, 2))
NOW = after_close(DAYS[-1])


@pytest.fixture
def store(tmp_path):
    rng = np.random.default_rng(0)
    f = rng.standard_normal((300, 1)) * 0.015
    R = f @ np.array([[1.0, 0.8, 1.2, 0.5]]) + rng.standard_normal((300, 4)) * 0.004
    s = SeriesStore(tmp_path / "data")
    s.append("prices_yf", price_rows(prices_from_returns(R, p0=50.0), NAMES, DAYS), source="t", retrieved_at=NOW)
    return s


def thesis_event(log, tid="t1", ticker="AAA", as_of=None, horizon=90, direction="long"):
    as_of = as_of or after_close(DAYS[-30])
    th = {"ticker": ticker, "direction": direction, "summary": "s", "variant_view": "v", "catalysts": ["c"],
          "kill_criteria": ["ARR growth below 15%"], "horizon_days": horizon,
          "citations": [{"doc_id": "d", "passage": "0123456789"}]}
    log.append(Event(type=EventType.THESIS_WRITTEN, event_time=as_of, known_time=as_of, source="analyst",
                     payload={"thesis_id": tid, "ticker": ticker, "as_of": as_of.isoformat(), "thesis": th}))


# ---------------------------------------------------------------- book editor
def test_book_round_trip_and_snapshot_event(tmp_path):
    p, log = tmp_path / "book.yaml", InMemoryEventLog()
    save_book(p, Portfolio(cash=15000.0, high_water_mark=15000.0, day_start_nav=15000.0))
    new = Portfolio(cash=12000.0, positions={"AAA": 60}, prices={"AAA": 50.0}, high_water_mark=15000.0,
                    day_start_nav=15000.0)
    assert book_diff(load_book(p), new) == {"cash": (15000.0, 12000.0), "AAA": (0.0, 60.0)}
    update_book(p, new, log)
    assert load_book(p) == new
    (ev,) = log.replay(types=[EventType.BOOK_SNAPSHOT])
    assert ev.payload["diff"]["AAA"] == [0.0, 60.0] and ev.payload["nav"] == pytest.approx(15000.0)
    with pytest.raises(ValueError):
        update_book(p, Portfolio(cash=float("nan")), log)


# ---------------------------------------------------------------- attribution
def test_factor_driven_book_is_mostly_factor_pnl(store):
    book = Portfolio(cash=0.0, positions={"AAA": 100, "CCC": 100}, prices={})
    a = pnl_attribution(store, book, NOW, basket=NAMES, window=120)
    assert a["total"] == pytest.approx(a["factor"] + a["idio"])
    assert abs(a["factor"]) > abs(a["idio"])                          # names move mostly with the factor
    assert a["date"] == DAYS[-1]


def test_attribution_total_equals_position_pnl(store):
    book = Portfolio(cash=0.0, positions={"BBB": -40}, prices={})
    a = pnl_attribution(store, book, NOW, basket=NAMES, window=120)
    closes = store.as_of("prices_yf", NOW, ["BBB|close"]).sort("obs_date")["value"].to_list()
    assert a["total"] == pytest.approx(-40 * (closes[-1] - closes[-2]))


# ---------------------------------------------------------------- queue
def queue(tmp_path, log):
    return TicketQueue(tmp_path / "queue.jsonl", log, RiskEngine(LIMITS, KillSwitch(tmp_path / "KILL")))


def test_queue_drafts_entry_from_verified_thesis_sized_whole_shares(tmp_path, store):
    log = InMemoryEventLog()
    thesis_event(log)
    q = queue(tmp_path, log)
    book = Portfolio(cash=15000.0, high_water_mark=15000.0, day_start_nav=15000.0)
    ids = q.build(store, book, NOW, position_pct=0.025)
    (d,) = [q.get(i) for i in ids]
    px = store.as_of("prices_yf", NOW, ["AAA|close"]).sort("obs_date")["value"][-1]
    assert d["ticket"]["side"] == "buy" and d["ticket"]["qty"] == int(0.025 * 15000 // px)
    assert d["status"] == "drafted" and "approved" in d["risk"] and d["source"] == "thesis:t1"
    assert q.build(store, book, NOW, position_pct=0.025) == []        # no duplicate drafts


def test_queue_exit_draft_when_horizon_passed(tmp_path, store):
    log = InMemoryEventLog()
    thesis_event(log, as_of=after_close(DAYS[-200]), horizon=30)
    px = store.as_of("prices_yf", NOW, ["AAA|close"]).sort("obs_date")["value"][-1]
    book = Portfolio(cash=10000.0, positions={"AAA": 20}, prices={"AAA": px}, high_water_mark=11000.0,
                     day_start_nav=11000.0)
    q = queue(tmp_path, log)
    (i,) = q.build(store, book, NOW, position_pct=0.025)
    d = q.get(i)
    assert d["kind"] == "exit" and d["ticket"]["side"] == "sell" and d["ticket"]["qty"] == 20
    assert d["risk"]["approved"]                                       # reducing risk is always allowed


def test_queue_lifecycle_requires_reasons_and_journals(tmp_path, store):
    log = InMemoryEventLog()
    thesis_event(log)
    thesis_event(log, tid="t2", ticker="CCC")
    q = queue(tmp_path, log)
    a, b = q.build(store, Portfolio(cash=15000.0, high_water_mark=15000.0, day_start_nav=15000.0), NOW, 0.025)
    with pytest.raises(ValueError):
        q.dismiss(b, "")
    q.dismiss(b, "Already enough semis exposure.")
    with pytest.raises(ValueError):
        q.accept(a, "ok")                                              # rationale too short
    q.accept(a, "Thesis verified, red team said proceed.")
    csv_text = q.export([a])
    assert "AAA" in csv_text and q.get(a)["status"] == "exported"
    q.mark_placed(a, fill_price=51.2, qty=7)
    assert q.get(a)["status"] == "placed"
    actions = [e.payload["action"] for e in log.replay(types=[EventType.PM_DECISION])]
    assert actions == ["dismiss", "accept", "placed"]
    with pytest.raises(PermissionError):
        q.accept(b, "changed my mind about this one")                  # dismissed: final


def test_queue_never_executes_anything():
    from parallax.pm.queue import TicketQueue as Q
    for verb in ("submit", "send", "execute", "route", "transmit"):
        assert not any(verb in a.lower() for a in dir(Q) if not a.startswith("_"))


def test_systematic_signals_are_watch_only(tmp_path, store):
    q = queue(tmp_path, InMemoryEventLog())
    assert q.build(store, Portfolio(cash=15000.0, high_water_mark=15000.0, day_start_nav=15000.0), NOW, 0.025) == []


# ---------------------------------------------------------------- journal
def test_decision_needs_rationale_and_outcome_review_is_expost(store):
    log = InMemoryEventLog()
    with pytest.raises(ValueError):
        decision(log, "accept", "AAA", "  ", direction="long", at=after_close(DAYS[-100]))
    decision(log, "accept", "AAA", "Verified thesis, proceed.", direction="long", at=after_close(DAYS[-100]))
    decision(log, "override_red_team", "CCC", "SMB churn is irrelevant here.", direction="short",
             at=after_close(DAYS[-10]))
    rev = outcome_review(log, store, NOW, horizons=(5, 21, 63))
    a = rev.filter(rev["ticker"] == "AAA").row(0, named=True)
    closes = store.as_of("prices_yf", NOW, ["AAA|close"]).sort("obs_date")
    c = dict(zip(closes["obs_date"].to_list(), closes["value"].to_list(), strict=True))
    i0 = DAYS.index(DAYS[-100])
    assert a["EXPOST_ret_5d"] == pytest.approx(c[DAYS[i0 + 5]] / c[DAYS[i0]] - 1)
    o = rev.filter(rev["ticker"] == "CCC").row(0, named=True)
    assert o["EXPOST_ret_21d"] is None                                 # not enough days yet: no number
    assert o["EXPOST_dir_ret_5d"] == pytest.approx(-o["EXPOST_ret_5d"])


# ---------------------------------------------------------------- morning brief
def ctx(tmp_path, store, log, now=NOW, **kw):
    return BriefContext(store=store, docs=DocStore(tmp_path / "data"), log=log, book=kw.get("book", Portfolio(
        cash=15000.0, high_water_mark=15000.0, day_start_nav=15000.0)), limits=LIMITS,
        kill=KillSwitch(tmp_path / "KILL"), now=now, state_dir=tmp_path, basket=NAMES,
        env=kw.get("env", {"SEC_USER_AGENT": False, "ANTHROPIC_API_KEY": False, "ollama": False,
                           "daily_job": False}))


def test_brief_has_all_sections_and_book_numbers(tmp_path, store):
    log = InMemoryEventLog()
    thesis_event(log)
    text, data = build(ctx(tmp_path, store, log))
    for h in ("## 1. Book", "## 2. Thesis monitor", "## 3. Idea pipeline", "## 4. Rates & vol",
              "## 5. System health"):
        assert h in text
    assert data["book"]["nav"] == 15000.0 and data["book"]["drawdown_state"] == "normal"
    assert "AAA" in text and "days left" in text


def test_brief_flags_kill_switch_stale_data_and_setup(tmp_path, store):
    log = InMemoryEventLog()
    KillSwitch(tmp_path / "KILL").engage("test")
    text, data = build(ctx(tmp_path, store, log, now=NOW + timedelta(days=12)))
    assert "KILL SWITCH ENGAGED" in text
    assert "prices_yf" in data["health"]["stale"]
    assert "SEC_USER_AGENT" in text and "not set" in text


def test_brief_thesis_monitor_new_filings_and_estimated_earnings(tmp_path, store):
    log = InMemoryEventLog()
    t_as_of = after_close(DAYS[-30])
    thesis_event(log, as_of=t_as_of)
    ds = DocStore(tmp_path / "data")
    ds.add([Doc(f"sec:{i}:press_release", "AAA", "8-K", t_as_of - timedelta(days=91 * i), "results", "press_release")
            for i in range(1, 4)] + [Doc("sec:new:mdna", "AAA", "10-Q", t_as_of + timedelta(days=3), "new", "mdna")])
    text, data = build(ctx(tmp_path, store, log))
    m = data["theses"][0]
    assert m["new_filings"] == ["sec:new:mdna"]
    assert m["days_left"] == 90 - (NOW.date() - t_as_of.date()).days
    assert m["next_earnings_est"] is not None and "estimated" in text


def test_brief_is_deterministic(tmp_path, store):
    log = InMemoryEventLog()
    thesis_event(log)
    c = ctx(tmp_path, store, log)
    assert build(c)[0] == build(c)[0]


def test_brief_survives_curve_not_yet_known(tmp_path, store):
    import polars as pl
    store.append("treasury_par", pl.DataFrame({"series": ["UST_PAR_2Y"], "obs_date": [DAYS[-1]], "value": [4.0],
                                                "known_time": [NOW + timedelta(days=400)]}), source="t",
                 retrieved_at=NOW)
    text, _ = build(ctx(tmp_path, store, InMemoryEventLog()))
    assert "curve not available" in text
