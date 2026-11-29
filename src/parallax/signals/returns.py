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


def raw_panel(store: SeriesStore, names: list[str], ts: datetime, field: str = "close") -> pl.DataFrame:
    """Wide obs_date x names of RAW (unadjusted) bar values known by ts."""
    a = store.as_of(BARS, ts, [f"{n}|{field}" for n in names])
    if a.is_empty():
        return pl.DataFrame({"obs_date": [], **{n: [] for n in names}},
                            schema={"obs_date": pl.Date, **{n: pl.Float64 for n in names}})
    w = a.with_columns(pl.col("series").str.split("|").list.get(0).alias("t")).pivot(
        on="t", index="obs_date", values="value").sort("obs_date")
    for n in names:
        if n not in w.columns:
            w = w.with_columns(pl.lit(None, dtype=pl.Float64).alias(n))
    return w.select(["obs_date", *names])


def actions_by_day(store: SeriesStore, names: list[str], ts: datetime) -> tuple[dict, dict]:
    """({date: {name: split_ratio}}, {date: {name: dividend}}) for actions known by ts."""
    splits: dict = {}
    divs: dict = {}
    for r in store.as_of("corp_actions", ts).iter_rows(named=True):
        n, kind = r["series"].split("|")
        if n in names:
            (splits if kind == "split" else divs).setdefault(r["obs_date"], {})[n] = r["value"]
    return splits, divs


def basket_returns(store: SeriesStore, names: list[str], ts: datetime):
    """Point-in-time total log returns from raw closes and ex-date actions known by ts.

    r[t] = log(C[t] * split[t] / (C[t-1] - div[t])): identical to differencing prices back-adjusted
    as of ts, but each return depends only on (C[t-1], C[t], actions on t), so it is exactly the
    same whatever later actions are known. Returns (return_dates, R, price_dates).
    """
    w = raw_panel(store, names, ts, "close")
    splits, divs = actions_by_day(store, names, ts)
    dates = w["obs_date"].to_list()
    C = w.select(names).to_numpy().astype(float)
    ratio = np.ones_like(C)
    div = np.zeros_like(C)
    col = {n: j for j, n in enumerate(names)}
    for i, d in enumerate(dates):
        for n, r in splits.get(d, {}).items():
            ratio[i, col[n]] = r
        for n, v in divs.get(d, {}).items():
            div[i, col[n]] = v
    with np.errstate(invalid="ignore", divide="ignore"):
        R = np.log(C[1:] * ratio[1:] / (C[:-1] - div[1:]))
    return dates[1:], R, dates
