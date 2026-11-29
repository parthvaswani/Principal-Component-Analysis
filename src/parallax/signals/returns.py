"""Point-in-time adjusted prices and returns for a basket, read only through the PIT store."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import polars as pl

from parallax.data.series_store import SeriesStore
from parallax.data.sources.prices import BARS, adjusted_close


def adjusted_closes(store: SeriesStore, names: list[str], ts: datetime) -> pl.DataFrame:
    """Wide frame obs_date x names of closes adjusted for splits/dividends KNOWN by ts."""
    acts_all = store.as_of("corp_actions", ts)
    frames = []
    for n in names:
        raw = store.as_of(BARS, ts, [f"{n}|close"]).select("obs_date", "value")
        if raw.is_empty():
            continue
        acts = (acts_all.filter(pl.col("series").str.starts_with(f"{n}|"))
                .with_columns(pl.col("series").str.split("|").list.get(1).alias("kind")))
        adj = adjusted_close(raw, acts, as_of=raw["obs_date"].max())
        frames.append(adj.rename({"adj_close": n}))
    if not frames:
        return pl.DataFrame(schema={"obs_date": pl.Date})
    out = frames[0]
    for f in frames[1:]:
        out = out.join(f, on="obs_date", how="full", coalesce=True)
    out = out.sort("obs_date")
    for n in names:                                       # names with no data at all: all-null column
        if n not in out.columns:
            out = out.with_columns(pl.lit(None, dtype=pl.Float64).alias(n))
    return out.select(["obs_date", *names])


def log_returns(wide: pl.DataFrame, names: list[str]) -> tuple[list, np.ndarray]:
    """(dates, R) with R[i] = log(P[i]/P[i-1]); NaN if either price is missing. dates[i] is the return day."""
    P = wide.select(names).to_numpy().astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.log(P[1:] / P[:-1])
    return wide["obs_date"].to_list()[1:], R
