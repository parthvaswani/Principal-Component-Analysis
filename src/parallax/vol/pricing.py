"""Option pricers on a forward. Deterministic; numpy-vectorised over strikes/vols.

Bachelier (normal):  call = df * [(F-K) N(d) + s sqrt(T) n(d)],  d = (F-K) / (s sqrt(T))
Black-76 (lognormal): call = df * [F N(d1) - K N(d2)]
Greeks are w.r.t. the forward (delta, gamma), the vol (vega) and time with df held fixed
(theta = -dPrice/dT, per year).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

_N, _n = norm.cdf, norm.pdf


def _sign(kind: str) -> int:
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")
    return 1 if kind == "call" else -1


def bachelier(F, K, sigma, T, df=1.0, kind="call"):
    w = _sign(kind)
    F, K, sigma = np.asarray(F, float), np.asarray(K, float), np.asarray(sigma, float)
    sd = sigma * math.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = np.where(sd > 0, (F - K) / np.where(sd > 0, sd, 1.0), 0.0)
        val = np.where(sd > 0, w * (F - K) * _N(w * d) + sd * _n(d), np.maximum(w * (F - K), 0.0))
    out = df * val
    return float(out) if out.ndim == 0 else out


def bachelier_greeks(F, K, sigma, T, df=1.0, kind="call") -> dict:
    w = _sign(kind)
    sd = sigma * math.sqrt(T)
    d = (F - K) / sd
    return {"delta": df * w * _N(w * d), "gamma": df * _n(d) / sd, "vega": df * math.sqrt(T) * _n(d),
            "theta": -df * sigma * _n(d) / (2 * math.sqrt(T))}


def black76(F, K, sigma, T, df=1.0, kind="call"):
    w = _sign(kind)
    F, K, sigma = np.asarray(F, float), np.asarray(K, float), np.asarray(sigma, float)
    sd = sigma * math.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        safe = np.where(sd > 0, sd, 1.0)
        d1 = np.log(F / K) / safe + 0.5 * safe
        d2 = d1 - safe
        val = np.where(sd > 0, w * (F * _N(w * d1) - K * _N(w * d2)), np.maximum(w * (F - K), 0.0))
    out = df * val
    return float(out) if out.ndim == 0 else out


def black76_greeks(F, K, sigma, T, df=1.0, kind="call") -> dict:
    w = _sign(kind)
    sd = sigma * math.sqrt(T)
    d1 = math.log(F / K) / sd + 0.5 * sd
    return {"delta": df * w * _N(w * d1), "gamma": df * _n(d1) / (F * sd), "vega": df * F * _n(d1) * math.sqrt(T),
            "theta": -df * F * _n(d1) * sigma / (2 * math.sqrt(T))}


def bsm(S, K, r, q, sigma, T, kind="call"):
    """Black-Scholes-Merton with continuous dividend yield q, via Black-76 on the forward."""
    return black76(S * math.exp((r - q) * T), K, sigma, T, math.exp(-r * T), kind)


def normal_to_lognormal(sigma_n: float, F: float, K: float, T: float) -> float:
    """Black vol giving the same (undiscounted) call price as the Bachelier vol."""
    from .implied import implied_vol
    return implied_vol(bachelier(F, K, sigma_n, T), F, K, T, 1.0, "call", "black")


def lognormal_to_normal(sigma_b: float, F: float, K: float, T: float) -> float:
    from .implied import implied_vol
    return implied_vol(black76(F, K, sigma_b, T), F, K, T, 1.0, "call", "bachelier")
