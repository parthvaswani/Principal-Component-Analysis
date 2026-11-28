"""PCA on yield-curve changes: factor model + rich/cheap residual signals.

Method
------
1. Work on daily *changes* in yields (levels are non-stationary).
2. At each date t, fit PCA on the trailing `window` days of changes ending at t-1.
   The day-t change is never used to fit the loadings that evaluate day t (no look-ahead).
3. Project day-t changes onto the first `k` components; the leftover is the residual:
   the part of each tenor's move the factor model (level/slope/curvature) can't explain.
4. Accumulate residuals over `lookback` days and z-score them against trailing history.
   A large positive value means the tenor's yield rose more than the factors imply
   (bond looks cheap); a large negative value means it looks rich.
5. Check whether the cumulative residual actually mean-reverts (AR(1) half-life).

Read docs/FIXED_INCOME_PCA.md before trusting any output. On smoothed public curves the
residuals are mostly interpolation noise, not tradeable mispricing.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class PCAFit:
    loadings: np.ndarray            # (n_tenors, k), unit-norm columns, sign-aligned
    explained_ratio: np.ndarray     # (k,) share of variance per component
    mean: np.ndarray                # (n_tenors,)


def _align_signs(loadings: np.ndarray, prev: np.ndarray | None) -> np.ndarray:
    """Eigenvector signs are arbitrary. Fix them so components don't flip between windows."""
    out = loadings.copy()
    for j in range(out.shape[1]):
        if prev is not None:
            ref = prev[:, j]
            if float(out[:, j] @ ref) < 0:
                out[:, j] *= -1
        elif j == 0:
            if out[:, 0].sum() < 0:         # PC1 ('level'): make loadings positive on average
                out[:, 0] *= -1
        else:
            # deterministic convention for the first window: largest-magnitude loading positive
            if out[np.argmax(np.abs(out[:, j])), j] < 0:
                out[:, j] *= -1
    return out


def fit_pca(changes: np.ndarray, k: int = 3, prev: np.ndarray | None = None) -> PCAFit:
    """PCA via eigendecomposition of the covariance of `changes` (T, N)."""
    if changes.ndim != 2 or changes.shape[0] < changes.shape[1] + 1:
        raise ValueError("need more observations than tenors")
    if not 1 <= k <= changes.shape[1]:
        raise ValueError("k out of range")
    mean = changes.mean(axis=0)
    cov = np.cov(changes - mean, rowvar=False)
    vals, vecs = np.linalg.eigh(cov)                 # ascending
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    loadings = _align_signs(vecs[:, :k], prev)
    return PCAFit(loadings, vals[:k] / vals.sum(), mean)


def rolling_residuals(yields: np.ndarray, window: int = 250, k: int = 3) -> np.ndarray:
    """Residual change per tenor per day, using only information available before each day.

    yields: (T, N) array of yield levels. Returns (T, N) with NaN for the first `window` rows.
    Row t of the output corresponds to the change from yields[t-1] to yields[t].
    """
    changes = np.diff(yields, axis=0)                # changes[i] = y[i+1] - y[i]
    T1, N = changes.shape
    resid = np.full((T1 + 1, N), np.nan)
    prev = None
    for i in range(window, T1):
        train = changes[i - window:i]                # strictly before change i
        fit = fit_pca(train, k, prev)
        prev = fit.loadings
        x = changes[i] - fit.mean
        resid[i + 1] = x - fit.loadings @ (fit.loadings.T @ x)
    return resid


def cumulative_residual(resid: np.ndarray, lookback: int = 20) -> np.ndarray:
    """Rolling sum of residual changes: a 'richness/cheapness' level per tenor."""
    out = np.full_like(resid, np.nan)
    for t in range(lookback - 1, resid.shape[0]):
        w = resid[t - lookback + 1:t + 1]
        if not np.isnan(w).any():
            out[t] = w.sum(axis=0)
    return out


def zscore(series: np.ndarray, window: int = 250) -> np.ndarray:
    """Trailing z-score using only past values (current value compared to the prior `window`)."""
    out = np.full_like(series, np.nan)
    for t in range(window, series.shape[0]):
        hist = series[t - window:t]
        if np.isnan(hist).any() or np.isnan(series[t]).any():
            continue
        sd = hist.std(axis=0, ddof=1)
        out[t] = np.where(sd > 0, (series[t] - hist.mean(axis=0)) / sd, np.nan)
    return out


def half_life(x: np.ndarray) -> float:
    """AR(1) half-life (in observations) of a series. inf if it does not mean-revert."""
    x = x[~np.isnan(x)]
    if len(x) < 30:
        return float("nan")
    y, lag = x[1:] - x[:-1], x[:-1] - x[:-1].mean()
    denom = float(lag @ lag)
    if denom == 0:
        return float("nan")
    b = float(lag @ y) / denom                       # regression of dx on x_{t-1}
    return float("inf") if b >= 0 else float(-np.log(2) / np.log1p(b))


def rich_cheap(z_latest: np.ndarray, tenors: list[str], threshold: float = 2.0) -> dict[str, str]:
    """Flag tenors whose cumulative residual z-score is extreme. Research output, not an order."""
    out = {}
    for name, z in zip(tenors, z_latest, strict=True):
        if np.isnan(z):
            continue
        if z >= threshold:
            out[name] = f"cheap (z={z:+.2f})"
        elif z <= -threshold:
            out[name] = f"rich (z={z:+.2f})"
    return out


def load_curve_csv(path: str | Path) -> tuple[list[date], list[str], np.ndarray]:
    """Load a CSV with a date column then one column per tenor. Rows with gaps are dropped.

    Works with the US Treasury daily par yield curve CSV (check its terms of use) or a FRED export.
    """
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    header, body = rows[0], rows[1:]
    tenors = header[1:]
    dates, data = [], []
    for r in body:
        try:
            vals = [float(v) for v in r[1:]]
        except ValueError:
            continue                                  # blank or non-numeric cell
        d = r[0]
        for fmt in ("%Y-%m-%d", "%m/%d/%Y"):
            try:
                dates.append(datetime.strptime(d, fmt).date())
                break
            except ValueError:
                continue
        else:
            continue
        data.append(vals)
    order = np.argsort(dates)
    return [dates[i] for i in order], tenors, np.array(data)[order]
