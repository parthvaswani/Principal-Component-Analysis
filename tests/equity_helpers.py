"""Synthetic equity markets with KNOWN structure, for testing the PCA-RV signal."""
from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl

from parallax.data import known_time as kt


def business_days(n: int, start: date = date(2018, 1, 2)) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def factor_market(T: int = 600, N: int = 12, seed: int = 0, phi: float = 0.9, idio_vol: float = 0.01):
    """Returns (T, N): r = B f + dX, with X an AR(1) (OU) residual level per name (half-life ~6.6d)."""
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((T, 2)) * np.array([0.012, 0.006])
    B = np.column_stack([rng.uniform(0.6, 1.4, N), rng.uniform(-1, 1, N)])
    X = np.zeros((T + 1, N))
    for t in range(1, T + 1):
        X[t] = phi * X[t - 1] + rng.standard_normal(N) * idio_vol
    eps = np.diff(X, axis=0)
    return f @ B.T + eps, B, X


def tickers(n: int) -> list[str]:
    return [f"S{i:02d}" for i in range(n)]


def prices_from_returns(R: np.ndarray, p0: float = 50.0) -> np.ndarray:
    return p0 * np.exp(np.vstack([np.zeros(R.shape[1]), np.cumsum(R, axis=0)]))


def price_rows(P: np.ndarray, names: list[str], days: list[date]) -> pl.DataFrame:
    rows = [(f"{n}|close", d, float(P[i, j]), kt.equity_close(d))
            for i, d in enumerate(days) for j, n in enumerate(names) if np.isfinite(P[i, j])]
    return pl.DataFrame(rows, schema={"series": pl.Utf8, "obs_date": pl.Date, "value": pl.Float64,
                                      "known_time": pl.Datetime("us", "UTC")}, orient="row")


def after_close(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, 23, 30, tzinfo=UTC)
