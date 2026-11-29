"""Day-over-day book P&L split into factor (basket PC1) and idiosyncratic parts. Deterministic.

Approximation, labelled as such: the factor is the basket's first principal component estimated on
the trailing window ending the previous day; each position's factor P&L = value x beta x factor move.
"""
from __future__ import annotations

import math
from datetime import datetime

import numpy as np

from parallax.data.series_store import SeriesStore
from parallax.risk.types import Portfolio
from parallax.signals.pca_rv import pca_factors
from parallax.signals.returns import basket_returns, raw_panel


def pnl_attribution(store: SeriesStore, book: Portfolio, ts: datetime, basket: list[str], window: int = 120) -> dict:
    held = [s for s, q in book.positions.items() if q]
    names = list(dict.fromkeys([*held, *basket]))
    rdates, R, _ = basket_returns(store, names, ts)
    closes = raw_panel(store, names, ts, "close")
    C = closes.select(names).to_numpy().astype(float)
    if len(rdates) < window + 1 or C.shape[0] < 2:
        return {"date": None, "total": 0.0, "factor": 0.0, "idio": 0.0, "note": "not enough price history"}
    bcols = [names.index(n) for n in basket]
    Rw = R[-window - 1:-1][:, bcols]
    full = np.isfinite(Rw).all(axis=0)
    pca = pca_factors(Rw[:, full], k=1)
    sd = Rw[:, full].std(axis=0, ddof=1)
    q = pca.eigvecs[:, 0] / np.where(sd > 0, sd, 1.0)
    F_hist = Rw[:, full] @ q
    r_today = R[-1][bcols][full]
    F_t = float(np.nan_to_num(r_today) @ q)
    total = factor = 0.0
    by_name = {}
    for s in held:
        j = names.index(s)
        c0, c1 = C[-2, j], C[-1, j]
        if not (math.isfinite(c0) and math.isfinite(c1)):
            continue
        pnl = book.positions[s] * (c1 - c0)
        x = R[-window - 1:-1, j]
        m = np.isfinite(x)
        beta = float(np.cov(x[m], F_hist[m])[0, 1] / np.var(F_hist[m], ddof=1)) if m.sum() > 20 else 0.0
        f = book.positions[s] * c0 * (math.exp(beta * F_t) - 1)
        total += pnl
        factor += f
        by_name[s] = {"pnl": pnl, "factor": f, "idio": pnl - f, "beta": beta}
    return {"date": rdates[-1], "total": total, "factor": factor, "idio": total - factor, "by_name": by_name}
