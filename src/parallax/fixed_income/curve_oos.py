"""Does the Treasury curve-PCA residual actually mean-revert? Out-of-sample style evaluation.

For each date t (all inputs known at t): z = trailing z-score of the rolling (lookback) sum of
PCA residuals. Label = residual FLOW over the next `horizon` days, sum(e[t+1..t+h]).
If residuals revert, high z is followed by negative flow: reversion IC = -Spearman(z_t, flow) > 0.

Why flow and not the change in the rolling sum: c[t+h]-c[t] = (next h residuals) - (last h
residuals) contains -c[t] itself, so it "reverts" mechanically even for pure noise (IC ~0.64 on
random walks in the test suite). Half-life is measured on the FULL running sum of residuals,
for the same reason (a rolling sum of noise always looks mean-reverting).
The t-stat uses a non-overlapping subsample (every `horizon`-th date) to avoid overlap inflation.
Every grid point is logged as a hypothesis trial; dates must be before the locked holdout.
"""
from __future__ import annotations

from datetime import date
from math import sqrt

import numpy as np
from scipy.stats import spearmanr

from parallax.backtest.holdout import HoldoutGuard
from parallax.backtest.registry import HypothesisRegistry

from .pca_curve import cumulative_residual, half_life, rolling_residuals, zscore

OOS_CAVEATS = [
    "Smoothed par curve: residuals are largely interpolation noise even if they 'revert'.",
    "Reversion in the residual is not a trade: costs, bid/ask and DV01-hedging are not included here.",
    "Pooled t-stat ignores cross-tenor correlation (residuals of neighbouring tenors are related).",
    "Research only; no fixed-income ticket is executable at this account size.",
]


def _ic(z: np.ndarray, fut: np.ndarray, horizon: int) -> tuple[float, float, int]:
    m = np.isfinite(z) & np.isfinite(fut)
    if m.sum() < 30:
        return float("nan"), float("nan"), int(m.sum())
    ic = float(spearmanr(z[m], fut[m]).statistic)
    sub = np.flatnonzero(m)[::horizon]
    n = len(sub)
    ic_s = float(spearmanr(z[sub], fut[sub]).statistic) if n > 3 else float("nan")
    t = ic_s * sqrt(max(n - 2, 1)) / sqrt(max(1 - ic_s ** 2, 1e-12))
    return -ic, -t, n


def evaluate(y: np.ndarray, tenors: list[str], window: int, k: int, lookback: int, horizon: int) -> dict:
    resid = rolling_residuals(y, window, k)
    c = cumulative_residual(resid, lookback)
    z = zscore(c, window)
    S = np.cumsum(np.nan_to_num(resid), axis=0)            # full running sum (resid is NaN only at the start)
    S[np.isnan(resid).all(axis=1)] = np.nan
    fut = np.full_like(c, np.nan)
    fut[:-horizon] = S[horizon:] - S[:-horizon]
    per = {}
    for j, name in enumerate(tenors):
        ic, t, n = _ic(z[:, j], fut[:, j], horizon)
        per[name] = {"reversion_ic": ic, "t_stat": t, "n_nonoverlap": n, "half_life_obs": half_life(S[:, j])}
    zp, fp = z.T.reshape(-1), fut.T.reshape(-1)
    ic, t, n = _ic(zp, fp, horizon)
    return {"pooled": {"reversion_ic": ic, "t_stat": t, "n_nonoverlap": n}, "per_tenor": per}


def run_oos(y: np.ndarray, tenors: list[str], dates: list[date], *, windows: list[int], k: int, lookback: int,
            horizon: int, guard: HoldoutGuard, registry: HypothesisRegistry, dataset: str = "") -> list[dict]:
    guard.assert_research_safe(dates)
    out = []
    for w in windows:
        params = {"window": w, "k": k, "lookback": lookback, "horizon": horizon, "tenors": tenors,
                  "start": dates[0].isoformat(), "end": dates[-1].isoformat()}
        rec = registry.register("curve_pca_oos", params, dataset=dataset)
        out.append({"trial_id": rec["id"], "params": params, **evaluate(y, tenors, w, k, lookback, horizon),
                    "caveats": list(OOS_CAVEATS)})
    return out
