"""PCA-regression relative value (after Avellaneda & Lee, 2010). Pure functions, no I/O.

For a basket and a signal day t, using only returns in the window ending at t:
1. Standardise returns, PCA on their correlation; the top-k eigenportfolios give factor returns.
2. Regress each name on the factors -> betas, R^2.
3. Idiosyncratic return e = r - beta.F (drift kept in, so a move today is visible today).
   X = cumulative e. Fit AR(1)/OU on X: X[s+1] = a + b X[s] + xi.
4. Mean-reverting only if 0 < b < 1, half-life <= max_half_life_days AND the Dickey-Fuller
   t-stat on X is below adf_crit (default 5% critical value). Without the DF test, ~36% of pure
   random walks pass the half-life filter at a 252-day window (small-sample AR(1) bias); with it ~5%.
   s-score = (X_last - m) / sigma_eq, m = a/(1-b), sigma_eq = sqrt(var(xi)/(1-b^2)).
5. s < -entry: "cheap vs peers"; s > +entry: "rich vs peers"; otherwise "neutral".

This is RELATIVE value: cheap versus what the basket's common factors imply, not a fair value.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl
import yaml


@dataclass(frozen=True)
class RVParams:
    window: int = 252
    k: int = 2
    entry: float = 1.25
    max_half_life_days: float = 30.0
    adf_crit: float = -2.87          # Dickey-Fuller 5% critical value (constant, n~250)

    @classmethod
    def from_yaml(cls, path: str | Path) -> RVParams:
        return cls(**yaml.safe_load(Path(path).read_text())["pca_rv"])

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class PCAResult:
    factors: np.ndarray      # (W, k) eigenportfolio returns
    eigvecs: np.ndarray      # (N, k) unit eigenvectors of the correlation matrix
    explained: np.ndarray    # (k,) share of total variance


@dataclass(frozen=True)
class OUFit:
    a: float
    b: float
    resid_var: float
    mean_reverting: bool
    half_life_days: float
    m: float
    sigma_eq: float
    adf_t: float = float("nan")      # Dickey-Fuller t-stat of (b - 1); more negative = stronger reversion


def pca_factors(Rw: np.ndarray, k: int) -> PCAResult:
    W, N = Rw.shape
    if not 1 <= k < N:
        raise ValueError("need 1 <= k < number of names")
    mu, sd = Rw.mean(axis=0), Rw.std(axis=0, ddof=1)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (Rw - mu) / sd
    C = Z.T @ Z / (W - 1)
    vals, vecs = np.linalg.eigh(C)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order[:k]]
    vecs = vecs * np.where(vecs.sum(axis=0) < 0, -1.0, 1.0)      # deterministic sign
    Q = vecs / sd[:, None]                                      # eigenportfolio weights
    return PCAResult(Rw @ Q, vecs, vals[:k] / vals.sum())


def ou_fit(x: np.ndarray) -> OUFit:
    x0, x1 = x[:-1], x[1:]
    A = np.column_stack([np.ones_like(x0), x0])
    (a, b), *_ = np.linalg.lstsq(A, x1, rcond=None)
    xi = x1 - (a + b * x0)
    var = float(xi.var(ddof=2)) if len(xi) > 2 else float("nan")
    se_b = float(np.sqrt(var * np.linalg.inv(A.T @ A)[1, 1])) if var > 0 else float("nan")
    adf_t = float((b - 1) / se_b) if se_b > 0 else float("nan")
    mr = bool(0 < b < 1) and var > 0
    if not mr:
        return OUFit(float(a), float(b), var, False, float("inf"), float("nan"), float("nan"), adf_t)
    return OUFit(float(a), float(b), var, True, float(np.log(2) / -np.log(b)),
                 float(a / (1 - b)), float(np.sqrt(var / (1 - b * b))), adf_t)


def _label(s: float, entry: float) -> str:
    if s < -entry:
        return "cheap vs peers"
    if s > entry:
        return "rich vs peers"
    return "neutral"


def signal_table(R: np.ndarray, names: list[str], t: int, params: RVParams) -> pl.DataFrame:
    """R: (T, N) daily log returns (NaN = no price). Uses rows t-window+1 .. t only."""
    W, k = params.window, params.k
    if t - W + 1 < 0 or t >= R.shape[0]:
        raise ValueError(f"need {W} returns ending at row {t}")
    Rw = R[t - W + 1:t + 1]
    ok = ~np.isnan(Rw).any(axis=0)
    if ok.sum() < k + 2:
        raise ValueError(f"only {int(ok.sum())} names with full history; need at least {k + 2}")
    pca = pca_factors(Rw[:, ok], k)
    F = np.column_stack([np.ones(W), pca.factors])
    rows = []
    for j, name in enumerate(names):
        base = {"ticker": name, "s_score": None, "half_life_days": None, "adf_t": None, "r2": None,
                "resid_vol_ann": None,
                **{f"beta_{i + 1}": None for i in range(k)}}
        if not ok[j]:
            rows.append({**base, "status": "insufficient history", "label": "no signal (insufficient history)"})
            continue
        r = Rw[:, j]
        coef, *_ = np.linalg.lstsq(F, r, rcond=None)
        fitted = F @ coef
        r2 = 1 - float(((r - fitted) ** 2).sum() / ((r - r.mean()) ** 2).sum())
        e = r - pca.factors @ coef[1:]                         # idiosyncratic return incl. drift
        X = np.cumsum(e)
        ou = ou_fit(X)
        row = {**base, "r2": r2, "adf_t": ou.adf_t, "resid_vol_ann": float((r - fitted).std(ddof=k + 1) * np.sqrt(252)),
               **{f"beta_{i + 1}": float(coef[i + 1]) for i in range(k)}}
        if (not ou.mean_reverting or ou.half_life_days > params.max_half_life_days
                or not ou.adf_t < params.adf_crit):
            hl = ou.half_life_days if ou.mean_reverting else None
            row.update(status="not mean-reverting", half_life_days=hl, label="no signal (not mean-reverting)")
        else:
            s = (X[-1] - ou.m) / ou.sigma_eq
            row.update(status="ok", s_score=float(s), half_life_days=ou.half_life_days,
                       label=_label(float(s), params.entry))
        rows.append(row)
    schema = {"ticker": pl.Utf8, "status": pl.Utf8, "label": pl.Utf8, "s_score": pl.Float64,
              "half_life_days": pl.Float64, "adf_t": pl.Float64, "r2": pl.Float64, "resid_vol_ann": pl.Float64,
              **{f"beta_{i + 1}": pl.Float64 for i in range(k)}}
    return pl.DataFrame(rows, schema=schema)
