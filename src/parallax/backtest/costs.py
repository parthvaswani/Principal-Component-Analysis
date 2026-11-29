"""Backtest cost model: commissions, spread (Corwin-Schultz from daily high/low), borrow."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class CostModel:
    commission_per_share: float
    commission_min: float
    commission_max_pct: float
    half_spread_floor_bps: float
    spread_lookback_days: int
    borrow_default_annual: float
    borrow_overrides: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> CostModel:
        d = yaml.safe_load(Path(path).read_text())
        d["borrow_overrides"] = dict(d.get("borrow_overrides") or {})
        return cls(**d)

    def commission(self, shares: float, price: float) -> float:
        if shares == 0:
            return 0.0
        c = max(self.commission_min, self.commission_per_share * abs(shares))
        return float(min(c, self.commission_max_pct * abs(shares) * price))

    def borrow_rate(self, ticker: str) -> float:
        return float(self.borrow_overrides.get(ticker, self.borrow_default_annual))


_K = 3 - 2 * np.sqrt(2)


def corwin_schultz(high: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Two-day high/low spread estimator (Corwin & Schultz 2012). Value at t uses days t-1 and t."""
    out = np.full(len(high), np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        hl = np.log(high / low) ** 2
        beta = hl[1:] + hl[:-1]
        gamma = np.log(np.maximum(high[1:], high[:-1]) / np.minimum(low[1:], low[:-1])) ** 2
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / _K - np.sqrt(gamma / _K)
        s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    out[1:] = np.where(np.isnan(s), np.nan, np.maximum(s, 0.0))
    return out


def trailing_half_spread(high: np.ndarray, low: np.ndarray, lookback: int, floor_bps: float) -> np.ndarray:
    """Half-spread estimate at t from the trailing `lookback` two-day estimates ending at t."""
    s = corwin_schultz(high, low)
    out = np.empty(len(s))
    for t in range(len(s)):
        w = s[max(0, t - lookback + 1):t + 1]
        m = np.nanmean(w) if np.isfinite(w).any() else np.nan
        out[t] = max(m / 2 if np.isfinite(m) else 0.0, floor_bps / 1e4)
    return out
