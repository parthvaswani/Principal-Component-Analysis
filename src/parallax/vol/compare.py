"""Implied vs realized vol for TLT/IEF, one row per option snapshot. RESEARCH ONLY.

Like-for-like (price-vol space): 30-day constant-maturity ATM implied vol vs trailing 20/60-day
close-to-close realized vol, both using only data known at the snapshot time.
APPROXIMATE yield-vol view: implied price vol / modified duration of a par bond at the proxy tenor
(TLT -> 30Y, IEF -> 10Y; ETF durations are not free data), vs realized normal vol of that par yield.
EX-POST column: realized vol over the 21 returns AFTER the snapshot. Diagnostic only, never a signal.
"""
from __future__ import annotations

import math
from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import polars as pl
from scipy.interpolate import PchipInterpolator

from parallax.data.series_store import SeriesStore
from parallax.data.sources.options import read_snapshots
from parallax.fixed_income.bonds import Bond, add_months, modified_duration
from parallax.fixed_income.butterfly import tenor_years
from parallax.fixed_income.data import par_wide
from parallax.signals.returns import basket_returns

from .realized import normal_vol_bp
from .surface import FILTERS_DEFAULT, atm_vol, build_surface, constant_maturity_atm, skew

VOL_CAVEATS = [
    "Snapshot history starts 2026-11-28: no implied-vs-realized conclusion is possible until months accumulate.",
    "Yahoo quotes can be stale/wide, and snapshots are taken when the command runs (weekend runs show Friday).",
    "American ETF options priced with European Black-76 on OTM quotes only: early-exercise bias reduced, not removed.",
    "Yield-vol column is an approximation (par-bond duration proxy for the ETF). No swaption/cap data.",
    "Research only.",
]
CURVE_TENORS = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]


def _rate_fn(store: SeriesStore, ts: datetime):
    w = par_wide(store, ts, CURVE_TENORS).drop_nulls()
    if w.is_empty():
        return None, None
    row = w.tail(1).to_dicts()[0]
    xs = np.array([tenor_years(c) for c in w.columns[1:]])
    ys = np.array([row[c] for c in w.columns[1:]]) / 100
    f = PchipInterpolator(xs, ys)
    return (lambda T: float(f(np.clip(T, xs[0], xs[-1])))), row


def _rv(R: np.ndarray, n: int) -> float:
    r = R[~np.isnan(R)]
    return float(r[-n:].std(ddof=1) * math.sqrt(252)) if len(r) >= n else math.nan


def vol_compare(store: SeriesStore, data_root: str | Path, ticker: str, cfg: dict,
                now: datetime | None = None) -> pl.DataFrame:
    now = now or datetime.now(UTC)
    snaps = read_snapshots(data_root, ticker, now)
    if snaps.is_empty():
        return pl.DataFrame()
    proxy = cfg["yield_proxy"].get(ticker)
    w20, w60 = cfg["realized_windows"]
    rows = []
    for ts in sorted(snaps["known_time"].unique()):
        rate, curve_row = _rate_fn(store, ts)
        row: dict = {"snapshot": ts, "date": ts.date()}
        if rate is None:
            rows.append({**row, "note": "no Treasury curve known at snapshot"})
            continue
        s = build_surface(snaps.filter(pl.col("known_time") == ts), ts, rate,
                          {**FILTERS_DEFAULT, **cfg["quote_filters"]}, cfg["parity_strikes"])
        iv30 = constant_maturity_atm(s, cfg["cm_days"])
        near = min(s.forwards, key=lambda e: abs((e - ts.date()).days - cfg["cm_days"]), default=None)
        dates, R, _ = basket_returns(store, [ticker], ts)
        r = R[:, 0] if R.size else np.array([])
        rv20, rv60 = _rv(r, w20), _rv(r, w60)
        row.update(iv30=iv30, atm_nearest=atm_vol(s, near) if near else math.nan,
                   skew=skew(s, near, cfg["skew_k"]) if near else math.nan,
                   rv20=rv20, rv60=rv60, iv_minus_rv20=iv30 - rv20, vrp20=iv30 ** 2 - rv20 ** 2,
                   n_quotes=s.quotes.height)
        if proxy:
            y = curve_row[f"UST_PAR_{proxy}"] / 100
            b = Bond(y, add_months(date(2024, 1, 15), round(12 * tenor_years(proxy))), date(2024, 1, 15))
            row["iv_yield_bp_approx"] = iv30 / modified_duration(b, y, date(2024, 1, 15)) * 1e4
            ys = par_wide(store, ts, [proxy])[f"UST_PAR_{proxy}"].drop_nulls().to_numpy()
            row["rv60_yield_bp"] = float(normal_vol_bp(ys, w60)[-1]) if len(ys) > w60 else math.nan
        # ex-post diagnostic: the 21 returns strictly after the snapshot date (uses later data on purpose)
        fdates, FR, _ = basket_returns(store, [ticker], now)
        after = np.array([x for d, x in zip(fdates, FR[:, 0] if FR.size else [], strict=False)
                          if d > ts.date() and np.isfinite(x)])
        row["EXPOST_rv_next21"] = float(after[:21].std(ddof=1) * math.sqrt(252)) if len(after) >= 21 else math.nan
        rows.append(row)
    return pl.DataFrame(rows)
