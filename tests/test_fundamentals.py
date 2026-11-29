from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from parallax.signals.fundamentals import (
    CFO,
    REVENUE,
    InsufficientPeers,
    company_metrics,
    latest_instant,
    quarters,
    ttm,
    valuation_table,
)

REV_OLD, REV_NEW = "us-gaap:Revenues", "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"


def _kt(end: date) -> datetime:
    return datetime(end.year, end.month, end.day, tzinfo=UTC) + timedelta(days=35)


def _dur(tk, concept, start, end, val, unit="USD"):
    return (f"{tk}|{concept}|{unit}|{start.isoformat()}", end, float(val), _kt(end))


def _inst(tk, concept, end, val, unit="USD"):
    return (f"{tk}|{concept}|{unit}|", end, float(val), _kt(end))


Q = [(date(2023, 1, 1), date(2023, 3, 31)), (date(2023, 4, 1), date(2023, 6, 30)),
     (date(2023, 7, 1), date(2023, 9, 30)), (date(2023, 10, 1), date(2023, 12, 31)),
     (date(2024, 1, 1), date(2024, 3, 31)), (date(2024, 4, 1), date(2024, 6, 30)),
     (date(2024, 7, 1), date(2024, 9, 30))]


def facts(tk="A", rev=(100, 110, 120, 130, 140, 150, 160), cfo_q=(20, 22, 24, 26, 28, 30, 32),
          capex_q=(5, 5, 5, 5, 6, 6, 6), shares=10.0, cash=300.0, debt=100.0):
    rows = []
    # revenue: 2023 quarterly under old concept (Q4 only via the annual), 2024 under the new concept
    rows.append(_dur(tk, REV_OLD, date(2022, 10, 1), date(2022, 12, 31), 90))   # Q4-22: enables YoY at Q3-24
    for i in range(3):
        rows.append(_dur(tk, REV_OLD, *Q[i], rev[i]))
    rows.append(_dur(tk, REV_OLD, date(2023, 1, 1), date(2023, 12, 31), sum(rev[:4])))
    for i in range(4, 7):
        rows.append(_dur(tk, REV_NEW, *Q[i], rev[i]))
    # cash flow statements only report year-to-date
    for fy, idx in ((2023, range(0, 4)), (2024, range(4, 7))):
        for i in idx:
            end = Q[i][1]
            rows.append(_dur(tk, "us-gaap:NetCashProvidedByUsedInOperatingActivities", date(fy, 1, 1), end,
                             sum(cfo_q[idx[0]:i + 1])))
            rows.append(_dur(tk, "us-gaap:PaymentsToAcquirePropertyPlantAndEquipment", date(fy, 1, 1), end,
                             sum(capex_q[idx[0]:i + 1])))
    rows.append(_inst(tk, "dei:EntityCommonStockSharesOutstanding", date(2024, 10, 25), shares, "shares"))
    rows.append(_inst(tk, "us-gaap:CashAndCashEquivalentsAtCarryingValue", date(2024, 9, 30), cash))
    rows.append(_inst(tk, "us-gaap:LongTermDebt", date(2024, 9, 30), debt))
    return pl.DataFrame(rows, schema={"series": pl.Utf8, "obs_date": pl.Date, "value": pl.Float64,
                                      "known_time": pl.Datetime("us", "UTC")}, orient="row")


def test_q4_derived_from_annual_and_concepts_merged():
    q = quarters(facts(), "A", REVENUE)
    assert q["value"].to_list() == [90, 100, 110, 120, 130, 140, 150, 160]
    assert q["end"].to_list() == [date(2022, 12, 31), *[e for _, e in Q]]


def test_cash_flow_quarters_from_year_to_date():
    q = quarters(facts(), "A", CFO)
    assert q["value"].to_list() == [20, 22, 24, 26, 28, 30, 32]


def test_ttm_and_gap_handling():
    q = quarters(facts(), "A", REVENUE)
    assert ttm(q) == (130 + 140 + 150 + 160, date(2024, 9, 30))
    assert ttm(q, end=date(2023, 12, 31)) == (460, date(2023, 12, 31))
    assert ttm(q.filter(pl.col("end") != date(2024, 6, 30))) is None        # missing quarter: no TTM


def test_latest_instant_on_or_before():
    f = facts()
    assert latest_instant(f, "A", ["us-gaap:CashAndCashEquivalentsAtCarryingValue"], date(2024, 12, 1)) == \
        (300.0, date(2024, 9, 30))
    assert latest_instant(f, "A", ["us-gaap:CashAndCashEquivalentsAtCarryingValue"], date(2024, 9, 1)) is None


def test_company_metrics_with_split_after_share_count():
    m = company_metrics(facts(), "A", price=20.0, as_of=date(2024, 12, 1),
                        splits=[(date(2024, 11, 15), 2.0)])          # 2:1 after the share count date
    assert m["status"] == "ok"
    assert m["shares"] == 20.0 and m["market_cap"] == 400.0
    assert m["ev"] == pytest.approx(400 + 100 - 300)
    # YoY: TTM to 2024-09-30 (130+140+150+160) vs TTM to 2023-09-30 (90+100+110+120)
    assert m["ttm_revenue"] == 580 and m["revenue_growth"] == pytest.approx(580 / 420 - 1)
    assert m["fcf_margin"] == pytest.approx(((26 + 28 + 30 + 32) - (5 + 6 + 6 + 6)) / 580)
    assert m["ev_sales"] == pytest.approx(200 / 580)


def test_missing_data_reports_reason_instead_of_vanishing():
    f = facts().filter(~pl.col("series").str.contains("Shares"))
    m = company_metrics(f, "A", price=20.0, as_of=date(2024, 12, 1), splits=[])
    assert m["status"].startswith("missing") and "shares" in m["status"]


def _peer(tk, growth, margin, rich=0.0):
    # build metrics directly: log(EV/S) = 0.5 + 3*growth + 2*margin (+ rich)
    return {"ticker": tk, "status": "ok", "revenue_growth": growth, "fcf_margin": margin,
            "ev_sales": float(np.exp(0.5 + 3 * growth + 2 * margin + rich)), "ttm_revenue": 1.0}


def test_valuation_regression_finds_the_rich_name():
    rng = np.random.default_rng(0)
    peers = [_peer(f"P{i}", rng.uniform(0.05, 0.4), rng.uniform(-0.1, 0.35)) for i in range(9)]
    peers.append(_peer("RICH", 0.2, 0.1, rich=np.log(1.4)))
    tab = valuation_table(peers, min_peers=6)
    r = tab.filter(pl.col("ticker") == "RICH").row(0, named=True)
    assert r["loo_premium"] == pytest.approx(0.4, abs=1e-6)                     # 40% above peer-implied
    assert r["label"] == "rich vs peer-implied"
    others = tab.filter(pl.col("ticker") != "RICH")["loo_premium"].to_numpy()
    assert np.all(np.abs(others) < 0.1)


def test_valuation_refuses_small_samples():
    with pytest.raises(InsufficientPeers):
        valuation_table([_peer(f"P{i}", 0.1 * i, 0.05) for i in range(5)], min_peers=6)


def test_valuation_skips_non_ok_rows_but_keeps_them_listed():
    peers = [_peer(f"P{i}", 0.05 * i, 0.02 * i) for i in range(7)] + [{"ticker": "X", "status": "missing shares"}]
    tab = valuation_table(peers, min_peers=6)
    assert tab.filter(pl.col("ticker") == "X")["status"].item() == "missing shares"
    assert tab.filter(pl.col("ticker") == "X")["loo_premium"].item() is None


def test_run_valuation_is_point_in_time(tmp_path):
    from parallax.data import known_time as kt
    from parallax.data.series_store import SeriesStore
    from parallax.signals.run import run_valuation

    store, rng = SeriesStore(tmp_path), np.random.default_rng(3)
    names = [f"C{i}" for i in range(8)]
    px_day = date(2024, 12, 2)
    for i, n in enumerate(names):
        g = 1 + rng.uniform(0.02, 0.1)
        rev = tuple(100 * g ** j for j in range(7))
        f = facts(n, rev=rev, cfo_q=tuple(r * rng.uniform(0.1, 0.3) for r in rev), shares=10.0 + i)
        store.append("xbrl", f, source="t", retrieved_at=datetime(2025, 1, 1, tzinfo=UTC))
        store.append("prices_yf", pl.DataFrame({"series": [f"{n}|close"], "obs_date": [px_day],
                                                "value": [float(rng.uniform(20, 80))],
                                                "known_time": [kt.equity_close(px_day)]}),
                     source="t", retrieved_at=datetime(2025, 1, 1, tzinfo=UTC))
    t = datetime(2024, 12, 3, tzinfo=UTC)
    base = run_valuation(store, names, t)
    assert base.filter(pl.col("loo_premium").is_not_null()).height == 8
    # a restatement filed later must not change the view at t
    late = facts("C0", rev=(1, 1, 1, 1, 1, 1, 999)).with_columns(
        pl.lit(datetime(2025, 3, 1, tzinfo=UTC)).cast(pl.Datetime("us", "UTC")).alias("known_time"))
    store.append("xbrl", late, source="t", retrieved_at=datetime(2025, 3, 2, tzinfo=UTC))
    assert run_valuation(store, names, t).equals(base)
    assert not run_valuation(store, names, datetime(2025, 3, 5, tzinfo=UTC)).equals(base)
