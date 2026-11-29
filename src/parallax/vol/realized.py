"""Trailing realized-vol estimators (annualised, 252 days). Value at t uses data up to t only;
NaN until the window is full."""
from __future__ import annotations

import math

import numpy as np

A = math.sqrt(252)


def _rolling(x: np.ndarray, window: int, fn) -> np.ndarray:
    out = np.full(len(x), np.nan)
    for t in range(window - 1, len(x)):
        out[t] = fn(x[t - window + 1:t + 1])
    return out


def close_to_close(close: np.ndarray, window: int) -> np.ndarray:
    """Lognormal vol of daily log returns; out[t] uses the `window` returns ending at t."""
    r = np.diff(np.log(np.asarray(close, float)))
    v = _rolling(r, window, lambda w: w.std(ddof=1) * A)
    return np.concatenate([[np.nan], v])


def normal_vol_bp(yields_pct: np.ndarray, window: int) -> np.ndarray:
    """Normal (absolute) vol in bp/year of daily changes in a yield given in percent."""
    d = np.diff(np.asarray(yields_pct, float)) * 100
    return np.concatenate([[np.nan], _rolling(d, window, lambda w: w.std(ddof=1) * A)])


def parkinson(high: np.ndarray, low: np.ndarray, window: int) -> np.ndarray:
    x = np.log(np.asarray(high, float) / np.asarray(low, float)) ** 2
    return _rolling(x, window, lambda w: math.sqrt(w.mean() / (4 * math.log(2))) * A)


def garman_klass(open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int) -> np.ndarray:
    hl = np.log(np.asarray(high, float) / np.asarray(low, float)) ** 2
    co = np.log(np.asarray(close, float) / np.asarray(open_, float)) ** 2
    x = 0.5 * hl - (2 * math.log(2) - 1) * co
    return _rolling(x, window, lambda w: math.sqrt(max(w.mean(), 0.0)) * A)


def ewma(close: np.ndarray, lam: float = 0.94) -> np.ndarray:
    """RiskMetrics EWMA vol of log returns."""
    r = np.diff(np.log(np.asarray(close, float)))
    out = np.full(len(r) + 1, np.nan)
    var = r[0] ** 2
    out[1] = math.sqrt(var) * A
    for t in range(1, len(r)):
        var = lam * var + (1 - lam) * r[t] ** 2
        out[t + 1] = math.sqrt(var) * A
    return out
