"""Point-in-time Treasury par curve as a wide frame (percent), from the PIT store."""
from __future__ import annotations

from datetime import date, datetime

import numpy as np
import polars as pl

from parallax.data.series_store import SeriesStore

from .butterfly import tenor_years


def par_wide(store: SeriesStore, ts: datetime, labels: list[str], start: date | None = None,
             end: date | None = None) -> pl.DataFrame:
    w = store.wide("treasury_par", ts, [f"UST_PAR_{lab}" for lab in labels])
    if start is not None:
        w = w.filter(pl.col("obs_date") >= start)
    if end is not None:
        w = w.filter(pl.col("obs_date") <= end)
    cols = [f"UST_PAR_{lab}" for lab in labels if f"UST_PAR_{lab}" in w.columns]
    return w.select(["obs_date", *cols])


def latest_curve(w: pl.DataFrame) -> tuple[date, np.ndarray, np.ndarray]:
    """(date, tenors in years, par yields as decimals) from the newest complete row."""
    row = w.drop_nulls().tail(1).to_dicts()[0]
    cols = sorted([c for c in row if c != "obs_date"], key=tenor_years)
    return row["obs_date"], np.array([tenor_years(c) for c in cols]), np.array([row[c] for c in cols]) / 100
