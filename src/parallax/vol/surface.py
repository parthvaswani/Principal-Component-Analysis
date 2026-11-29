"""Implied-vol surface from an option-chain snapshot (TLT/IEF ETF options). RESEARCH ONLY.

1. Basic quote quality: bid > 0, ask >= bid, (ask-bid)/mid <= max_rel_spread, days in range.
2. Forward per expiry from put-call parity on the `parity_strikes` strikes nearest spot (median of
   K + (C - P)/df): this absorbs the ETF's distributions without modelling them.
3. Out-of-the-money quotes only (calls K >= F, puts K < F), |ln(K/F)| <= max_abs_log_moneyness.
4. Black-76 implied vol on the mid, discounting at the Treasury rate for that maturity.
Caveat: these are AMERICAN options priced with a European model; OTM-only keeps the early-exercise
premium small but not zero.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time

import numpy as np
import polars as pl

from parallax.data.calendar import ET

from .implied import implied_vol

FILTERS_DEFAULT = {"min_days": 7, "max_days": 400, "max_rel_spread": 0.40, "max_abs_log_moneyness": 0.30,
                   "otm_only": True}


@dataclass
class Surface:
    snap: datetime
    forwards: dict[date, float]
    quotes: pl.DataFrame          # expiry, T, F, strike, k, right, mid, iv


def _expiry_dt(d: date) -> datetime:
    return datetime.combine(d, time(16, 0), tzinfo=ET).astimezone(UTC)


def _T(expiry: date, snap: datetime) -> float:
    return (_expiry_dt(expiry) - snap).total_seconds() / (365 * 86400)


def _quality(df: pl.DataFrame, snap: datetime, p: dict) -> pl.DataFrame:
    days = pl.col("expiry").map_elements(lambda e: _T(e, snap) * 365, return_dtype=pl.Float64)
    return df.with_columns(days.alias("_days")).filter(
        (pl.col("bid") > 0) & (pl.col("ask") >= pl.col("bid")) & (pl.col("mid") > 0)
        & ((pl.col("ask") - pl.col("bid")) / pl.col("mid") <= p["max_rel_spread"])
        & (pl.col("_days") >= p["min_days"]) & (pl.col("_days") <= p["max_days"])).drop("_days")


def filter_quotes(df: pl.DataFrame, snap: datetime, forward: dict[date, float], params: dict) -> pl.DataFrame:
    q = _quality(df, snap, params).filter(pl.col("expiry").is_in(list(forward)))
    if q.is_empty() or not forward:
        return q
    F = pl.col("expiry").replace_strict(forward, return_dtype=pl.Float64)
    q = q.with_columns(F.alias("F")).filter(
        (pl.col("strike") / pl.col("F")).log().abs() <= params["max_abs_log_moneyness"])
    if params.get("otm_only", True):
        q = q.filter(((pl.col("right") == "C") & (pl.col("strike") >= pl.col("F")))
                     | ((pl.col("right") == "P") & (pl.col("strike") < pl.col("F"))))
    return q.drop("F")


def parity_forward(df: pl.DataFrame, expiry: date, discount: float, spot: float, n: int) -> float:
    e = df.filter(pl.col("expiry") == expiry)
    c = e.filter(pl.col("right") == "C").select("strike", pl.col("mid").alias("c"))
    p = e.filter(pl.col("right") == "P").select("strike", pl.col("mid").alias("p"))
    both = c.join(p, on="strike").with_columns((pl.col("strike") - spot).abs().alias("_d")).sort("_d").head(n)
    if both.is_empty():
        return math.nan
    return float(np.median(both["strike"] + (both["c"] - both["p"]) / discount))


def build_surface(df: pl.DataFrame, snap: datetime, rate: Callable[[float], float],
                  params: dict | None = None, parity_strikes: int = 6) -> Surface:
    p = params or FILTERS_DEFAULT
    good = _quality(df, snap, p)
    spot = float(df["underlying"].drop_nulls().median()) if df["underlying"].drop_nulls().len() else math.nan
    fwd: dict[date, float] = {}
    for e in sorted(good["expiry"].unique()):
        T = _T(e, snap)
        F = parity_forward(good, e, math.exp(-rate(T) * T), spot, parity_strikes)
        if math.isfinite(F):
            fwd[e] = F
    q = filter_quotes(df, snap, fwd, p)
    rows = []
    for r in q.iter_rows(named=True):
        T = _T(r["expiry"], snap)
        F = fwd[r["expiry"]]
        iv = implied_vol(r["mid"], F, r["strike"], T, math.exp(-rate(T) * T),
                         "call" if r["right"] == "C" else "put", "black")
        rows.append({"expiry": r["expiry"], "T": T, "F": F, "strike": r["strike"], "k": math.log(r["strike"] / F),
                     "right": r["right"], "mid": r["mid"], "iv": iv})
    quotes = pl.DataFrame(rows, schema={"expiry": pl.Date, "T": pl.Float64, "F": pl.Float64, "strike": pl.Float64,
                                        "k": pl.Float64, "right": pl.Utf8, "mid": pl.Float64, "iv": pl.Float64})
    return Surface(snap, fwd, quotes)


def _smile(s: Surface, expiry: date) -> tuple[np.ndarray, np.ndarray]:
    e = s.quotes.filter((pl.col("expiry") == expiry) & pl.col("iv").is_not_nan()).sort("k")
    return e["k"].to_numpy(), e["iv"].to_numpy()


def atm_vol(s: Surface, expiry: date) -> float:
    k, iv = _smile(s, expiry)
    if len(k) == 0:
        return math.nan
    return float(np.interp(0.0, k, iv))


def skew(s: Surface, expiry: date, kk: float) -> float:
    k, iv = _smile(s, expiry)
    if len(k) == 0 or k.min() > -kk or k.max() < kk:
        return math.nan
    return float(np.interp(-kk, k, iv) - np.interp(kk, k, iv))


def constant_maturity_atm(s: Surface, days: int) -> float:
    """ATM vol at a fixed maturity by linear interpolation of total variance in T; NaN if not bracketed."""
    pts = sorted((float(s.quotes.filter(pl.col("expiry") == e)["T"][0]), atm_vol(s, e)) for e in s.forwards
                 if s.quotes.filter(pl.col("expiry") == e).height)
    pts = [(t, v) for t, v in pts if math.isfinite(v)]
    target = days / 365
    for (t0, v0), (t1, v1) in zip(pts, pts[1:], strict=False):
        if t0 <= target <= t1:
            w = v0 ** 2 * t0 + (v1 ** 2 * t1 - v0 ** 2 * t0) * (target - t0) / (t1 - t0)
            return math.sqrt(w / target)
    return math.nan
