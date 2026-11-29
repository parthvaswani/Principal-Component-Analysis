"""Deterministic crowding / correlation stats for the red team (and the PM). Point-in-time."""
from __future__ import annotations

import math
from datetime import datetime

import numpy as np

from parallax.data.series_store import SeriesStore
from parallax.risk.types import Portfolio
from parallax.signals.pca_rv import pca_factors
from parallax.signals.returns import basket_returns


def crowding_stats(store: SeriesStore, ticker: str, book: Portfolio, ts: datetime, basket: list[str],
                   window: int = 60, ticket_notional: float = 0.0) -> dict:
    held = [s for s in book.positions if s != ticker and book.positions[s] != 0]
    names = list(dict.fromkeys([ticker, *held, *basket]))
    _, R, _ = basket_returns(store, names, ts)
    R = R[-window:]
    col = {n: j for j, n in enumerate(names)}
    r0 = R[:, 0]
    out: dict = {"window": window}
    for s in held:
        x = R[:, col[s]]
        m = np.isfinite(r0) & np.isfinite(x)
        out[f"corr_{s}"] = float(np.corrcoef(r0[m], x[m])[0, 1]) if m.sum() > 10 else math.nan
    corrs = [v for k, v in out.items() if k.startswith("corr_") and math.isfinite(v)]
    out["max_abs_corr"] = max(corrs, key=abs) if corrs else math.nan
    bcols = [col[n] for n in basket if n in col]
    Rb = R[:, bcols]
    full = np.isfinite(Rb).all(axis=0)
    if full.sum() >= 3 and np.isfinite(r0).all():
        F = pca_factors(Rb[:, full], k=1).factors[:, 0]
        out["pc1_beta"] = float(np.cov(r0, F)[0, 1] / np.var(F, ddof=1))
    else:
        out["pc1_beta"] = math.nan
    gross = book.gross + abs(ticket_notional)
    out["gross_share_after"] = (abs(book.mv(ticker)) + abs(ticket_notional)) / gross if gross > 0 else 0.0
    return out
