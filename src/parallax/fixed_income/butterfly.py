"""Treasury butterflies and curve spreads on the par curve. RESEARCH ONLY.

Fly level (bp) = 2*body - short wing - long wing.
Weights are in DV01 units with the body at +1 (long the body, short the wings = positioned
for the fly to fall, i.e. a "cheap" body richening):
- 50/50: each wing carries half the body's DV01, so the package is DV01-neutral.
- PCA: wing weights chosen so the package has zero exposure to curve level (PC1) and slope (PC2),
  using loadings fit on the trailing window of daily changes known at each date.
Roll-down only (no repo/financing data): yield pick-up from ageing along an unchanged curve.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import polars as pl
from scipy.interpolate import PchipInterpolator

from .bonds import Bond, add_months, dv01
from .pca_curve import fit_pca, zscore

FI_CAVEATS = [
    "Research only: fixed-income tickets are never executable at this account size.",
    "Built on Treasury's smoothed par curve (constant-maturity, not real bonds): residuals are mostly fitting noise.",
    "No repo/financing data: carry is roll-down only.",
    "Micro Treasury Yield futures (~$10/bp) are shown only as a sizing reference; no free futures data.",
]


def tenor_years(label: str) -> float:
    m = re.fullmatch(r"([\d.]+)([MY])", label.removeprefix("UST_PAR_"))
    if not m:
        raise ValueError(label)
    return float(m.group(1)) / (12 if m.group(2) == "M" else 1)


def fly_level_bp(y_short: float, y_body: float, y_long: float) -> float:
    """Yields as decimals."""
    return (2 * y_body - y_short - y_long) * 1e4


def weights_5050() -> dict[str, float]:
    return {"short": -0.5, "body": 1.0, "long": -0.5}


def pca_weights(L: np.ndarray) -> dict[str, float]:
    """L: (3 legs [short, body, long], >=2 PCs). Body = +1; wings make PC1 and PC2 exposure zero."""
    A = np.array([[L[0, 0], L[2, 0]], [L[0, 1], L[2, 1]]])
    ws, wl = np.linalg.solve(A, -np.array([L[1, 0], L[1, 1]]))
    return {"short": float(ws), "body": 1.0, "long": float(wl)}


def tenor_dv01(years: float, par_yield: float) -> float:
    """$ per bp per $1mm face of a par bond with this maturity (on a coupon date)."""
    s = date(2024, 1, 15)
    b = Bond(par_yield, add_months(s, round(12 * years)), s)
    return dv01(b, par_yield, s) * 1e4


def rolldown_bp(curve: dict[float, float], years: float, horizon_years: float) -> float:
    """Yield roll-down in bp for a constant-maturity point over the horizon (curve in percent)."""
    xs = np.array(sorted(curve))
    f = PchipInterpolator(xs, np.array([curve[x] for x in xs]))
    return float((f(years) - f(max(years - horizon_years, xs[0]))) * 100)


def fly_history(wide: pl.DataFrame, legs: tuple[str, str, str], z_window: int = 250, pca_window: int = 250
                ) -> pl.DataFrame:
    """Per date: fly level (bp), trailing z-score, PCA wing weights. Uses only data up to each date."""
    cols = sorted([c for c in wide.columns if c.startswith("UST_PAR_")], key=tenor_years)
    Y = wide.select(cols).to_numpy().astype(float)
    ix = [cols.index(f"UST_PAR_{lab}") for lab in legs]
    fly = (2 * Y[:, ix[1]] - Y[:, ix[0]] - Y[:, ix[2]]) * 100
    z = zscore(fly[:, None], z_window)[:, 0]
    ch = np.diff(Y, axis=0)
    ws, wl = np.full(len(Y), np.nan), np.full(len(Y), np.nan)
    prev = None
    for t in range(pca_window, len(Y)):
        win = ch[t - pca_window:t]
        ok = ~np.isnan(win).any(axis=0)
        if not all(ok[i] for i in ix):
            continue
        keep = np.flatnonzero(ok)
        fit = fit_pca(win[:, keep], k=2, prev=prev if prev is not None and prev.shape[0] == len(keep) else None)
        prev = fit.loadings
        L = fit.loadings[[int(np.flatnonzero(keep == i)[0]) for i in ix]]
        try:
            w = pca_weights(L)
        except np.linalg.LinAlgError:          # degenerate window (e.g. curve did not move): no weights
            continue
        ws[t], wl[t] = w["short"], w["long"]
    return pl.DataFrame({"obs_date": wide["obs_date"], "fly_bp": fly, "z": z, "w_short_pca": ws, "w_long_pca": wl},
                        nan_to_null=True)


@dataclass(frozen=True)
class FITicket:
    """A fixed-income trade IDEA. Never executable: it carries no path to any broker and fails
    construction if anyone tries to mark it as not research-only."""

    name: str
    legs: list[tuple[str, float]]          # (tenor, DV01 weight; body +1)
    dv01_target: float                     # $ per bp of the body leg
    rationale: str
    as_of: date
    research_only: bool = True
    caveats: list[str] = field(default_factory=lambda: list(FI_CAVEATS))

    def __post_init__(self) -> None:
        if not self.research_only:
            raise ValueError("fixed-income tickets are research-only at this account size")

    @property
    def executable(self) -> bool:
        return False

    def micro_yield_futures_lots(self, dv01_per_lot: float = 10.0) -> dict[str, float]:
        """Sizing reference only: CME Micro Treasury Yield futures carry ~$10/bp each."""
        return {t: w * self.dv01_target / dv01_per_lot for t, w in self.legs}
