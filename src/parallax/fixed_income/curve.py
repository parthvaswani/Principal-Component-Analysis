"""Par curve -> zero/discount/forward curve, and key-rate durations.

Steps: PCHIP (shape-preserving) interpolation of par yields to semiannual nodes 0.5y..30y
(flat beyond the quoted range), bootstrap discount factors from par bonds priced at 100,
log-linear interpolation of discount factors between nodes (piecewise-flat forwards).

Caveat: the input Treasury par curve is itself a smoothed fit, and bills are treated as
semiannual par instruments. Good for risk measures; not a source of bond-level mispricing.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.interpolate import PchipInterpolator

from .bonds import Bond, _g_terms

NODES = np.arange(1, 61) / 2.0                     # 0.5y .. 30y
KEY_TENORS = [0.25, 1, 2, 5, 7, 10, 20, 30]


@dataclass(frozen=True)
class Curve:
    tenors: np.ndarray
    par_in: np.ndarray
    shift: Callable[[np.ndarray], np.ndarray] | None
    node_par: np.ndarray
    node_df: np.ndarray

    def par_at(self, t: float | np.ndarray) -> np.ndarray:
        tt = np.clip(np.asarray(t, dtype=float), self.tenors[0], self.tenors[-1])
        p = PchipInterpolator(self.tenors, self.par_in)(tt)
        return p + (self.shift(np.asarray(t, dtype=float)) if self.shift else 0.0)

    def discount(self, t: float) -> float:
        if t <= 0:
            return 1.0
        x = np.concatenate([[0.0], NODES])
        ln = np.concatenate([[0.0], np.log(self.node_df)])
        if t <= x[-1]:
            return float(np.exp(np.interp(t, x, ln)))
        slope = (ln[-1] - ln[-2]) / (x[-1] - x[-2])
        return float(np.exp(ln[-1] + slope * (t - x[-1])))

    def zero(self, t: float) -> float:
        """Semiannually compounded zero rate."""
        return float(2 * (self.discount(t) ** (-1 / (2 * t)) - 1))

    def forward(self, t1: float, t2: float) -> float:
        """Simple forward rate between t1 and t2."""
        return float((self.discount(t1) / self.discount(t2) - 1) / (t2 - t1))

    def bumped(self, shift: Callable[[np.ndarray], np.ndarray]) -> Curve:
        return build_curve(self.tenors, self.par_in, shift)


def build_curve(tenors: np.ndarray, par: np.ndarray, shift: Callable[[np.ndarray], np.ndarray] | None = None
                ) -> Curve:
    """tenors in years (ascending), par yields as decimals."""
    tenors, par = np.asarray(tenors, dtype=float), np.asarray(par, dtype=float)
    tmp = Curve(tenors, par, shift, np.empty(0), np.empty(0))
    y = tmp.par_at(NODES)
    df = np.empty(len(NODES))
    annuity = 0.0
    for n in range(len(NODES)):
        df[n] = (1 - y[n] / 2 * annuity) / (1 + y[n] / 2)
        annuity += df[n]
    return Curve(tenors, par, shift, y, df)


def price_on_curve(b: Bond, settle: date, c: Curve) -> float:
    """Dirty price per 100 from curve discount factors (cash-flow times in coupon periods / 2)."""
    cfs, w = _g_terms(b, settle)
    return float(sum(cf * c.discount((j + w) / 2) for j, cf in cfs))


def _tri(i: int) -> Callable[[np.ndarray], np.ndarray]:
    """Triangular weight for key tenor i: 1 at the key, linear to 0 at its neighbours, flat beyond the ends."""
    k = KEY_TENORS
    lo = k[i - 1] if i > 0 else None
    hi = k[i + 1] if i < len(k) - 1 else None

    def f(t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        left = np.where(t <= k[i], 1.0, 0.0) if lo is None else np.where((t > lo) & (t <= k[i]),
                                                                           (t - lo) / (k[i] - lo), 0.0)
        right = np.where(t > k[i], 1.0, 0.0) if hi is None else np.where((t > k[i]) & (t < hi),
                                                                           (hi - t) / (hi - k[i]), 0.0)
        return left + right
    return f


def _dur(b: Bond, settle: date, c: Curve, shape: Callable[[np.ndarray], np.ndarray], h: float) -> float:
    p0 = price_on_curve(b, settle, c)
    pu = price_on_curve(b, settle, c.bumped(lambda t: h * shape(t)))
    pd = price_on_curve(b, settle, c.bumped(lambda t: -h * shape(t)))
    return (pd - pu) / (2 * h * p0)


def effective_duration(b: Bond, settle: date, c: Curve, h: float = 1e-4) -> float:
    """Duration for a parallel shift of the PAR curve."""
    return _dur(b, settle, c, lambda t: np.ones_like(np.asarray(t, dtype=float)), h)


def key_rate_durations(b: Bond, settle: date, c: Curve, h: float = 1e-4) -> dict:
    """Triangular par-curve bumps at KEY_TENORS (Ho 1992). They sum to the effective duration."""
    return {k: _dur(b, settle, c, _tri(i), h) for i, k in enumerate(KEY_TENORS)}
