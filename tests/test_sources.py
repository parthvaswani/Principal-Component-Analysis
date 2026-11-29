"""Parsers for every public source, tested offline against saved samples.

Treasury and FRED fixtures are real downloads (US government data, public domain).
EDGAR fixtures follow SEC's JSON schema with values trimmed by hand. The yfinance fixture is
synthetic data in yfinance's shape: we don't commit Yahoo's data.
"""
import json
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import polars as pl
import pytest

from parallax.data import known_time as kt
from parallax.data.sources import edgar, fred, options, prices, treasury

FX = Path(__file__).parent / "fixtures"


# ---------------------------------------------------------------- Treasury
def test_treasury_parse_long_format():
    df = treasury.parse(FX.joinpath("treasury_2024.csv").read_text())
    assert set(df.columns) == {"series", "obs_date", "value"}
    row = df.filter((pl.col("series") == "UST_PAR_10Y") & (pl.col("obs_date") == date(2024, 12, 31)))
    assert row["value"].item() == pytest.approx(4.58)
    assert "UST_PAR_1M" in df["series"].unique().to_list()


def test_treasury_blank_cells_dropped_and_old_headers_ok():
    df = treasury.parse(FX.joinpath("treasury_2002_snip.csv").read_text())
    assert "UST_PAR_30Y" not in df["series"].unique().to_list()      # 30y blank in 2002
    assert df.filter(pl.col("series") == "UST_PAR_20Y").height > 0


def test_treasury_tenor_labels_map_to_years():
    assert treasury.tenor_years("UST_PAR_1.5M") == pytest.approx(0.125)
    assert treasury.tenor_years("UST_PAR_6M") == pytest.approx(0.5)
    assert treasury.tenor_years("UST_PAR_30Y") == 30


def test_treasury_url_mentions_year():
    assert "2024" in treasury.url(2024) and treasury.url(2024).startswith("https://home.treasury.gov/")


# ---------------------------------------------------------------- FRED
def test_fred_parse_skips_missing():
    df = fred.parse(FX.joinpath("fred_DGS10.csv").read_text(), "DGS10")
    assert df.filter(pl.col("obs_date") == date(2024, 11, 28)).height == 0     # Thanksgiving blank
    assert df.filter(pl.col("obs_date") == date(2024, 11, 20))["value"].item() == pytest.approx(4.41)
    assert set(df["series"].unique()) == {"DGS10"}


def test_fred_parse_accepts_legacy_header_and_dot_missing():
    df = fred.parse("DATE,DGS2\n2020-01-01,.\n2020-01-02,1.58\n", "DGS2")
    assert df.height == 1 and df["value"].item() == pytest.approx(1.58)


# ---------------------------------------------------------------- EDGAR
def test_edgar_requires_user_agent_with_contact(monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(edgar.MissingUserAgent):
        edgar.user_agent()
    monkeypatch.setenv("SEC_USER_AGENT", "just a name")
    with pytest.raises(edgar.MissingUserAgent):
        edgar.user_agent()
    monkeypatch.setenv("SEC_USER_AGENT", "Jane Doe jane@example.com")
    assert edgar.user_agent() == "Jane Doe jane@example.com"


def test_edgar_company_tickers():
    m = edgar.parse_company_tickers(json.loads(FX.joinpath("edgar_company_tickers.json").read_text()))
    assert m["CRWD"] == 1535527 and edgar.cik10(m["NVDA"]) == "0001045810"


def test_edgar_submissions_known_time_from_acceptance():
    f = edgar.parse_submissions(json.loads(FX.joinpath("edgar_submissions_CRWD.json").read_text()), "CRWD")
    r = f.filter(pl.col("accession") == "0001535527-24-000040").row(0, named=True)
    assert r["form"] == "10-Q" and r["report_date"] == date(2024, 10, 31)
    assert r["known_time"] == kt.edgar_acceptance("2024-12-04T16:10:11.000Z")


def test_edgar_facts_point_in_time_restatement():
    subs = edgar.parse_submissions(json.loads(FX.joinpath("edgar_submissions_CRWD.json").read_text()), "CRWD")
    facts = edgar.parse_companyfacts(json.loads(FX.joinpath("edgar_companyfacts_CRWD.json").read_text()),
                                     "CRWD", edgar.accession_known_times(subs))
    assets = facts.filter(pl.col("series") == "CRWD|us-gaap:Assets|USD|").sort("known_time")
    assert assets["value"].to_list() == [7837000000.0, 7840000000.0]          # restated next quarter
    assert assets["known_time"][1] == kt.edgar_acceptance("2024-12-04T16:10:11.000Z")
    q2 = facts.filter(pl.col("series") == "CRWD|us-gaap:Revenues|USD|2024-05-01")
    assert q2.height == 2 and q2["obs_date"].unique().to_list() == [date(2024, 7, 31)]


def test_edgar_fact_with_unknown_accession_uses_conservative_filed_date():
    facts = edgar.parse_companyfacts(json.loads(FX.joinpath("edgar_companyfacts_CRWD.json").read_text()),
                                     "CRWD", {})
    q1 = facts.filter(pl.col("series") == "CRWD|us-gaap:Revenues|USD|2024-02-01")
    assert q1["known_time"].item() == kt.edgar_filed_fallback(date(2024, 6, 5))


# ---------------------------------------------------------------- prices (yfinance shape)
def _yf_frame():
    idx = pd.DatetimeIndex(["2024-06-06", "2024-06-07", "2024-06-10", "2024-06-11"]).tz_localize("America/New_York")
    # Yahoo-style: Close/Volume already divided by the later 10:1 split
    return pd.DataFrame({"Open": [124.0, 119.8, 120.4, 121.8], "High": [125.6, 121.7, 123.1, 122.9],
                         "Low": [118.3, 118.0, 117.0, 118.7], "Close": [121.0, 120.9, 121.8, 120.9],
                         "Adj Close": [120.7, 120.5, 121.4, 120.6],
                         "Volume": [664_696_000, 412_386_000, 313_434_100, 222_551_200],
                         "Dividends": [0.0, 0.0, 0.0, 0.01], "Stock Splits": [0.0, 0.0, 10.0, 0.0]}, index=idx)


def test_yf_parse_undoes_split_adjustment():
    bars, actions = prices.parse_yf_history(_yf_frame(), "NVDA")
    close = bars.filter(pl.col("series") == "NVDA|close").sort("obs_date")
    assert close["value"].to_list()[:2] == pytest.approx([1210.0, 1209.0])        # pre-split raw
    assert close["value"].to_list()[2:] == pytest.approx([121.8, 120.9])
    vol = bars.filter((pl.col("series") == "NVDA|volume") & (pl.col("obs_date") == date(2024, 6, 6)))
    assert vol["value"].item() == pytest.approx(66_469_600)
    sp = actions.filter(pl.col("series") == "NVDA|split")
    assert sp["obs_date"].item() == date(2024, 6, 10) and sp["value"].item() == 10.0
    assert actions.filter(pl.col("series") == "NVDA|div")["value"].item() == pytest.approx(0.01)
    assert "NVDA|adjclose" not in bars["series"].unique().to_list()               # we don't keep Yahoo's adj


def test_adjusted_close_only_uses_actions_known_by_as_of():
    bars, actions = prices.parse_yf_history(_yf_frame(), "NVDA")
    raw = bars.filter(pl.col("series") == "NVDA|close").select("obs_date", "value")
    acts = actions.with_columns(pl.col("series").str.split("|").list.get(1).alias("kind"))
    before = prices.adjusted_close(raw, acts, as_of=date(2024, 6, 7))
    assert before.filter(pl.col("obs_date") == date(2024, 6, 6))["adj_close"].item() == pytest.approx(1210.0)
    after = prices.adjusted_close(raw, acts, as_of=date(2024, 6, 10))
    assert after.filter(pl.col("obs_date") == date(2024, 6, 6))["adj_close"].item() == pytest.approx(121.0)
    full = prices.adjusted_close(raw, acts, as_of=date(2024, 6, 11))
    dfac = 1 - 0.01 / 121.8                                                      # div on 6/11, prev close 121.8
    assert full.filter(pl.col("obs_date") == date(2024, 6, 10))["adj_close"].item() == pytest.approx(121.8 * dfac)
    assert full.filter(pl.col("obs_date") == date(2024, 6, 11))["adj_close"].item() == pytest.approx(120.9)


def test_adjusted_close_future_split_does_not_change_past_view():
    bars, actions = prices.parse_yf_history(_yf_frame(), "NVDA")
    raw = bars.filter(pl.col("series") == "NVDA|close").select("obs_date", "value")
    acts = actions.with_columns(pl.col("series").str.split("|").list.get(1).alias("kind"))
    v1 = prices.adjusted_close(raw.filter(pl.col("obs_date") <= date(2024, 6, 7)), acts, as_of=date(2024, 6, 7))
    extra = pl.DataFrame({"series": ["NVDA|split"], "obs_date": [date(2025, 1, 2)], "value": [4.0],
                          "known_time": [datetime(2025, 1, 2, 14, 30, tzinfo=UTC)], "kind": ["split"]})
    v2 = prices.adjusted_close(raw.filter(pl.col("obs_date") <= date(2024, 6, 7)),
                               pl.concat([acts, extra], how="diagonal"), as_of=date(2024, 6, 7))
    assert v1.equals(v2)


def test_stooq_parse():
    df = prices.parse_stooq("Date,Open,High,Low,Close,Volume\n2024-06-10,1,2,0.5,1.5,100\n", "NVDA")
    assert df.filter(pl.col("series") == "NVDA|close")["value"].item() == 1.5


# ---------------------------------------------------------------- options snapshot
def test_options_snapshot_rows():
    calls = pd.DataFrame({"contractSymbol": ["TLT261204C00090000"], "strike": [90.0], "lastPrice": [0.5],
                          "bid": [0.45], "ask": [0.55], "volume": [10.0], "openInterest": [100],
                          "impliedVolatility": [0.12],
                          "lastTradeDate": [pd.Timestamp("2026-11-27 18:00", tz="UTC")]})
    puts = calls.assign(contractSymbol=["TLT261204P00090000"])
    t = datetime(2026, 11, 28, 15, tzinfo=UTC)
    df = options.chain_rows("TLT", "2026-12-04", calls, puts, underlying=89.1, retrieved_at=t)
    assert df.height == 2 and set(df["right"]) == {"C", "P"}
    assert df["known_time"].unique().to_list() == [t] and df["underlying"][0] == 89.1
    assert df["mid"][0] == pytest.approx(0.5) and df["yahoo_iv"][0] == pytest.approx(0.12)


def test_intraday_partial_bar_is_dropped():
    bars, _ = prices.parse_yf_history(_yf_frame(), "NVDA")
    at_noon = datetime(2024, 6, 11, 16, 0, tzinfo=UTC)                           # 12:00 ET on 6/11
    kept = prices.drop_incomplete(bars, at_noon)
    assert date(2024, 6, 11) not in kept["obs_date"].to_list()
    assert date(2024, 6, 10) in kept["obs_date"].to_list()


def test_options_read_snapshots_point_in_time(tmp_path):
    calls = pd.DataFrame({"contractSymbol": ["X"], "strike": [90.0], "bid": [1.0], "ask": [1.2]})
    t1, t2 = datetime(2026, 11, 27, 21, tzinfo=UTC), datetime(2026, 11, 28, 21, tzinfo=UTC)
    d = tmp_path / "options" / "TLT"; d.mkdir(parents=True)
    options.chain_rows("TLT", "2026-12-04", calls, calls, 89.0, t1).write_parquet(d / "a.parquet")
    options.chain_rows("TLT", "2026-12-04", calls, calls, 89.5, t2).write_parquet(d / "b.parquet")
    assert options.read_snapshots(tmp_path, "TLT", t1)["underlying"].unique().to_list() == [89.0]
    assert options.read_snapshots(tmp_path, "TLT", t2).height == 4


def test_choose_expiries_spans_the_term_structure():
    today = date(2026, 11, 29)
    weeklies = [f"2026-12-{d:02d}" for d in (2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 24, 28, 30)]
    monthlies = ["2027-01-15", "2027-02-19", "2027-03-19", "2027-06-18", "2027-12-17", "2028-01-21"]
    non_monthly_far = ["2027-01-29", "2027-02-26"]
    got = options.choose_expiries(weeklies + monthlies + non_monthly_far, today, max_n=30)
    assert set(weeklies) <= set(got)                                   # all near weeklies kept
    assert {"2027-01-15", "2027-02-19", "2027-03-19", "2027-06-18", "2027-12-17"} <= set(got)
    assert "2028-01-21" not in got and not set(non_monthly_far) & set(got)   # beyond 400d / non-monthly


def test_filter_quotes_with_no_forwards_is_empty_not_a_crash():
    from datetime import UTC, datetime

    from parallax.vol.surface import FILTERS_DEFAULT, filter_quotes
    calls = pd.DataFrame({"contractSymbol": ["X"], "strike": [90.0], "bid": [1.0], "ask": [1.2]})
    df = options.chain_rows("TLT", "2026-12-24", calls, calls, 89.0, datetime(2026, 11, 28, tzinfo=UTC))
    assert filter_quotes(df, datetime(2026, 11, 28, tzinfo=UTC), {}, FILTERS_DEFAULT).height == 0


def test_fetcher_retry_never_faster_than_site_interval(monkeypatch):
    import httpx

    from parallax.data.sources import http as H
    sleeps = []
    monkeypatch.setattr(H.time, "sleep", lambda s: sleeps.append(s))
    replies = iter([httpx.Response(429), httpx.Response(429, headers={"retry-after": "9"}),
                    httpx.Response(200, text="ok")])
    f = H.Fetcher(min_interval_s=6.0, transport=httpx.MockTransport(lambda req: next(replies)))
    assert f.get("https://api.example.test/x") == b"ok"
    retry_waits = [s for s in sleeps if s >= 6.0]
    assert len(retry_waits) >= 2 and max(retry_waits) >= 9.0


def test_gdelt_429_is_reported_not_raised(tmp_path):
    import httpx

    from parallax.data.docstore import DocStore
    from parallax.data.raw_cache import RawCache
    from parallax.data.sources.gdelt import fetch_headlines

    class F:
        def get(self, u):
            req = httpx.Request("GET", u)
            raise httpx.HTTPStatusError("429", request=req, response=httpx.Response(429, request=req))
    assert fetch_headlines({"CRWD": "CrowdStrike"}, DocStore(tmp_path), RawCache(tmp_path), F()) == {"CRWD": -1}
