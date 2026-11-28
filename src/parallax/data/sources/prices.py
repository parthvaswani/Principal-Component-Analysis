"""Daily equity bars: yfinance (primary) and Stooq (fallback). Both are unofficial/free sources.

yfinance quirk: its "Close"/OHLC/Volume and Dividends are already SPLIT-adjusted using every split
known today (only "Adj Close" adds dividend adjustment). That is restated history, not what was
printed. We undo the split adjustment to recover raw prints, store splits and dividends as their
own point-in-time events, and re-adjust ourselves as of any date with adjusted_close().

Caveats: no delisted tickers (survivorship bias); Yahoo's terms restrict automated use, so this
is for personal research and the data is never redistributed.
"""
from __future__ import annotations

import csv
import io
from datetime import UTC, date, datetime

import numpy as np
import polars as pl

from .. import known_time as kt
from ..raw_cache import RawCache
from ..series_store import SeriesStore, stamp_known_time

BARS = "prices_yf"
ACTIONS = "corp_actions"
STOOQ = "prices_stooq"
_FIELDS = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
_SCHEMA = {"series": pl.Utf8, "obs_date": pl.Date, "value": pl.Float64, "known_time": pl.Datetime("us", "UTC")}


def parse_yf_history(pdf, ticker: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """pandas frame from yf.Ticker(t).history(auto_adjust=False, actions=True) -> (bars, actions)."""
    dates = [ts.date() for ts in pdf.index]
    splits = pdf["Stock Splits"].fillna(0).to_numpy(dtype=float) if "Stock Splits" in pdf else np.zeros(len(dates))
    ratio = np.where(splits > 0, splits, 1.0)
    # factor_after[i] = product of split ratios with ex-date strictly after dates[i]
    factor_after = np.append(np.cumprod(ratio[::-1])[::-1][1:], 1.0)
    bars, acts = [], []
    for col, name in _FIELDS.items():
        if col not in pdf:
            continue
        v = pdf[col].to_numpy(dtype=float)
        raw = v / factor_after if name == "volume" else v * factor_after
        raw = np.round(raw, 0 if name == "volume" else 6)
        bars += [(f"{ticker}|{name}", d, float(x), kt.equity_close(d))
                 for d, x in zip(dates, raw, strict=True) if np.isfinite(x)]
    divs = pdf["Dividends"].fillna(0).to_numpy(dtype=float) if "Dividends" in pdf else np.zeros(len(dates))
    for i, d in enumerate(dates):
        if splits[i] > 0:
            acts.append((f"{ticker}|split", d, float(splits[i]), kt.corporate_action(d)))
        if divs[i] > 0:
            acts.append((f"{ticker}|div", d, round(float(divs[i] * factor_after[i]), 6), kt.corporate_action(d)))
    return (pl.DataFrame(bars, schema=_SCHEMA, orient="row"), pl.DataFrame(acts, schema=_SCHEMA, orient="row"))


def drop_incomplete(rows: pl.DataFrame, retrieved_at: datetime) -> pl.DataFrame:
    """Drop bars whose session had not closed when we downloaded them (intraday partial bars)."""
    return rows.filter(pl.col("known_time") <= retrieved_at)


def adjusted_close(raw: pl.DataFrame, actions: pl.DataFrame, as_of: date) -> pl.DataFrame:
    """Back-adjust raw closes for splits and dividends with ex-date <= as_of.

    raw: (obs_date, value). actions: (obs_date=ex_date, value, kind in {'split','div'}).
    Prices before each ex-date are scaled by 1/ratio (split) or (1 - D/prev_close) (dividend).
    """
    r = raw.filter(pl.col("obs_date") <= as_of).sort("obs_date")
    d = r["obs_date"].to_list()
    px = r["value"].to_numpy().astype(float)
    factor = np.ones(len(d))
    for a in actions.filter(pl.col("obs_date") <= as_of).sort("obs_date").iter_rows(named=True):
        before = np.array([x < a["obs_date"] for x in d], dtype=bool)
        if not before.any():
            continue
        if a["kind"] == "split":
            factor[before] /= a["value"]
        elif a["kind"] == "div":
            prev_close = px[np.flatnonzero(before)[-1]]
            if prev_close > 0:
                factor[before] *= 1.0 - a["value"] / prev_close
    return pl.DataFrame({"obs_date": d, "adj_close": px * factor}, schema={"obs_date": pl.Date,
                                                                          "adj_close": pl.Float64})


def parse_stooq(text: str, ticker: str) -> pl.DataFrame:
    """Stooq daily CSV. NOTE: provider-adjusted, not raw; treat as a fallback only."""
    rows = list(csv.DictReader(io.StringIO(text)))
    out = []
    for r in rows:
        d = date.fromisoformat(r["Date"])
        for col, name in _FIELDS.items():
            if r.get(col):
                out.append((f"{ticker}|{name}", d, float(r[col]), kt.equity_close(d)))
    return pl.DataFrame(out, schema=_SCHEMA, orient="row")


def fetch_yf(tickers: list[str], cache: RawCache, store: SeriesStore) -> dict[str, int]:
    import yfinance as yf
    added: dict[str, int] = {}
    for t in tickers:
        now = datetime.now(UTC)
        pdf = yf.Ticker(t).history(period="max", auto_adjust=False, actions=True)
        if pdf.empty:
            added[t] = -1
            continue
        cache.put("yfinance", pdf.to_csv().encode(), f"yfinance:{t}:history:max", "csv", now)
        bars, acts = parse_yf_history(pdf, t.upper())
        bars = drop_incomplete(bars, now)
        stamped = stamp_known_time(store, BARS, bars.drop("known_time"), kt.equity_close, now)
        n = store.append(BARS, stamped, source="yfinance", retrieved_at=now)
        store.append(ACTIONS, drop_incomplete(acts, now), source="yfinance", retrieved_at=now)
        added[t] = n
    return added


def fetch_stooq(tickers: list[str], cache: RawCache, store: SeriesStore, fetcher) -> dict[str, int]:
    added: dict[str, int] = {}
    for t in tickers:
        now = datetime.now(UTC)
        u = f"https://stooq.com/q/d/l/?s={t.lower()}.us&i=d"
        body = fetcher.get(u)
        cache.put("stooq", body, u, "csv", now)
        text = body.decode("utf-8", "replace")
        if not text.startswith("Date,"):
            added[t] = -1    # error page / browser-verification challenge: we do not bypass bot checks
            continue
        rows = drop_incomplete(parse_stooq(text, t.upper()), now)
        stamped = stamp_known_time(store, STOOQ, rows.drop("known_time"), kt.equity_close, now)
        added[t] = store.append(STOOQ, stamped, source="stooq", retrieved_at=now)
    return added
