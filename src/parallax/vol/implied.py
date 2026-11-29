"""Implied volatility (Black-76 or Bachelier) with no-arbitrage checks first.

Never invents a vol: prices below intrinsic, at/above the upper bound (Black: F for calls,
K for puts), or with time value too small to invert return NaN and a reason.
"""
from __future__ import annotations

import math

from scipy.optimize import brentq

from .pricing import bachelier, black76


def implied_vol_detail(price: float, F: float, K: float, T: float, df: float = 1.0, kind: str = "call",
                       model: str = "black") -> tuple[float, str]:
    if T <= 0 or df <= 0:
        return math.nan, "non-positive expiry or discount factor"
    p = price / df
    intrinsic = max(F - K, 0.0) if kind == "call" else max(K - F, 0.0)
    scale = max(abs(F), abs(K), 1e-12)
    tol = 1e-12 * scale
    if p < intrinsic - tol:
        return math.nan, "price below intrinsic value (arbitrage)"
    tv = p - intrinsic
    if intrinsic == 0.0 and tv <= tol:          # OTM: a tiny positive price is not "zero vol"
        return math.nan, "price too small to invert"
    if abs(tv) <= tol:
        return 0.0, "price at intrinsic value: zero vol"
    if model == "black":
        if F <= 0 or K <= 0:
            return math.nan, "Black needs positive forward and strike"
        upper = F if kind == "call" else K
        if p >= upper - tol:
            return math.nan, "price at/above the no-arbitrage upper bound"

        def f(s):
            return black76(F, K, s, T, 1.0, kind) - p
        lo, hi = 1e-9, 1.0
    elif model == "bachelier":
        def f(s):
            return bachelier(F, K, s, T, 1.0, kind) - p
        lo, hi = 1e-14 * scale, max(tv, 1e-12) * math.sqrt(2 * math.pi / T) * 2 + abs(F - K)
    else:
        raise ValueError("model must be 'black' or 'bachelier'")
    for _ in range(60):
        if f(hi) > 0:
            break
        hi *= 2
    else:
        return math.nan, "could not bracket the implied vol"
    if f(lo) > 0:
        return math.nan, "price too small to invert"
    return float(brentq(f, lo, hi, xtol=1e-16, rtol=1e-13, maxiter=500)), "ok"


def implied_vol(price: float, F: float, K: float, T: float, df: float = 1.0, kind: str = "call",
                model: str = "black") -> float:
    return implied_vol_detail(price, F, K, T, df, kind, model)[0]
