"""FRED series via the public fredgraph.csv download (no API key needed)."""
from __future__ import annotations

import csv
import io
from datetime import UTC, date, datetime

import polars as pl

from .. import known_time as kt
from ..raw_cache import RawCache
from ..series_store import SeriesStore, stamp_known_time

DATASET = "fred"
DEFAULT_SERIES = ["DGS1MO", "DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3", "DGS5", "DGS7", "DGS10", "DGS20",
                  "DGS30", "T10Y2Y", "T10Y3M"]


def url(series_id: str, start: date | None = None) -> str:
    u = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    return u + (f"&cosd={start.isoformat()}" if start else "")


def parse(text: str, series_id: str) -> pl.DataFrame:
    rows = list(csv.reader(io.StringIO(text.lstrip("﻿"))))
    out = []
    for r in rows[1:]:
        if len(r) < 2 or not r[1].strip() or r[1].strip() == ".":
            continue
        out.append((series_id, date.fromisoformat(r[0].strip()), float(r[1])))
    return pl.DataFrame(out, schema={"series": pl.Utf8, "obs_date": pl.Date, "value": pl.Float64}, orient="row")


def fetch(series_ids: list[str], cache: RawCache, store: SeriesStore, fetcher, start: date | None = None) -> int:
    """All DGS*/T10Y* series here come from H.15, so they share the H.15 publication rule."""
    added = 0
    for sid in series_ids:
        now = datetime.now(UTC)
        body = fetcher.get(url(sid, start))
        cache.put("fred", body, url(sid, start), "csv", now)
        rows = parse(body.decode("utf-8"), sid)
        added += store.append(DATASET, stamp_known_time(store, DATASET, rows, kt.fred_h15, now),
                              source="fred", retrieved_at=now)
    return added
