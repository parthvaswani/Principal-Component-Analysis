"""Freshness report for every dataset (used by `parallax data-status` and the UI Data tab)."""
from __future__ import annotations

from pathlib import Path

import polars as pl

from .catalog import CATALOG
from .series_store import SeriesStore


def data_status(root: str | Path) -> list[dict]:
    store = SeriesStore(root)
    out = []
    names = sorted(set(CATALOG) | set(store.datasets()))
    for name in names:
        meta = CATALOG.get(name, {"source": "?", "known": "?", "caveats": ["not in catalog"]})
        row = {"dataset": name, "rows": 0, "series": 0, "last_obs": None, "last_known": None,
               "source": meta["source"], "known_rule": meta["known"], "caveats": meta["caveats"]}
        if name == "options":
            files = list((Path(root) / "options").glob("*/*.parquet"))
            if files:
                df = pl.concat([pl.read_parquet(f) for f in files])
                row.update(rows=df.height, series=df["ticker"].n_unique(), last_known=df["known_time"].max())
        elif name == "edgar_filings":
            p = Path(root) / "pit" / "edgar_filings.parquet"
            if p.exists():
                df = pl.read_parquet(p)
                row.update(rows=df.height, series=df["ticker"].n_unique(), last_obs=df["filing_date"].max(),
                           last_known=df["known_time"].max())
        else:
            h = store.history(name)
            if h.height:
                row.update(rows=h.height, series=h["series"].n_unique(), last_obs=h["obs_date"].max(),
                           last_known=h["known_time"].max())
        out.append(row)
    return out
