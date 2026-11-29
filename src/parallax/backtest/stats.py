"""Performance statistics, including the multiple-testing correction.

Deflated Sharpe ratio (Bailey & Lopez de Prado, 2014): the probability that the true Sharpe
exceeds the Sharpe you'd expect from the BEST of N unskilled trials. More trials -> higher bar.
Sharpe inputs to PSR/DSR are per-period (daily), not annualised.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

_N = NormalDist()
EULER_GAMMA = 0.5772156649015329


def sharpe(r: np.ndarray, periods: int = 252) -> float:
    r = np.asarray(r, dtype=float)
    if len(r) < 2:
        return 0.0
    sd = r.std(ddof=1)
    return 0.0 if sd == 0 else float(r.mean() / sd * math.sqrt(periods))


def max_drawdown(nav: np.ndarray) -> float:
    nav = np.asarray(nav, dtype=float)
    peak = np.maximum.accumulate(nav)
    return float(np.max(1 - nav / peak)) if len(nav) else 0.0


def _moments(r: np.ndarray) -> tuple[float, float, float]:
    sd = r.std(ddof=1)
    sr = r.mean() / sd
    z = (r - r.mean()) / r.std(ddof=0)
    return float(sr), float((z ** 3).mean()), float((z ** 4).mean())


def probabilistic_sharpe(r: np.ndarray, sr_benchmark: float = 0.0) -> float:
    r = np.asarray(r, dtype=float)
    if len(r) < 3 or r.std(ddof=1) == 0:
        return 0.5
    sr, g3, g4 = _moments(r)
    denom = 1 - g3 * sr + (g4 - 1) / 4 * sr * sr
    if denom <= 0:
        return 0.5
    return float(_N.cdf((sr - sr_benchmark) * math.sqrt(len(r) - 1) / math.sqrt(denom)))


def expected_max_sharpe(n_trials: int, trial_sr_var: float) -> float:
    if n_trials <= 1:
        return 0.0
    a = (1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / n_trials)
    b = EULER_GAMMA * _N.inv_cdf(1 - 1 / (n_trials * math.e))
    return float(math.sqrt(trial_sr_var) * (a + b))


def deflated_sharpe(r: np.ndarray, n_trials: int, trial_sr_var: float | None = None) -> float:
    """trial_sr_var: variance of (daily) Sharpe across trials; default = null estimator variance 1/(T-1)."""
    r = np.asarray(r, dtype=float)
    var = trial_sr_var if trial_sr_var is not None else 1.0 / max(len(r) - 1, 1)
    return probabilistic_sharpe(r, expected_max_sharpe(n_trials, var))
