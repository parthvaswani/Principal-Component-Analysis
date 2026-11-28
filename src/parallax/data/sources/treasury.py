"""US Treasury daily par yield curve (home.treasury.gov). Public domain.

Caveat: par yields are read off a smoothed fitted curve (monotone convex spline over on-the-run
bills/notes/bonds). Residuals from it are mostly fitting noise, not tradeable mispricing.
"""
from __future__ import annotations

import csv
import io
import re
from datetime import UTC, datetime

import polars as pl

from .. import known_time as kt
from ..raw_cache import RawCache
from ..series_store import SeriesStore, stamp_known_time

DATASET = "treasury_par"
BASE = "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv"


def url(year: int) -> str:
    return (f"{BASE}/{year}/all?type=daily_treasury_yield_curve&field_tdr_date_value={year}"
            "&page&_format=csv")


def _label(col: str) -> str:
    m = re.fullmatch(r"\s*([\d.]+)\s*(Mo|Month|Yr|Year)s?\s*", col)
    if not m:
        raise ValueError(f"unknown Treasury tenor column {col!r}")
    return f"UST_PAR_{m.group(1)}{'M' if m.group(2).startswith('Mo') else 'Y'}"


def tenor_years(series: str) -> float:
    m = re.fullmatch(r"UST_PAR_([\d.]+)([MY])", series)
    if not m:
        raise ValueError(series)
    n = float(m.group(1))
    return n / 12 if m.group(2) == "M" else n


def parse(text: str) -> pl.DataFrame:
    rows = list(csv.reader(io.StringIO(text.lstrip("﻿"))))
    header, body = rows[0], rows[1:]
    labels = [_label(c) for c in header[1:]]
    out = []
    for r in body:
        if not r or not r[0].strip():
            continue
        d = datetime.strptime(r[0].strip(), "%m/%d/%Y").date()
        for lab, v in zip(labels, r[1:], strict=False):
            if v.strip() and v.strip().upper() != "N/A":
                out.append((lab, d, float(v)))
    return pl.DataFrame(out, schema={"series": pl.Utf8, "obs_date": pl.Date, "value": pl.Float64}, orient="row")


def fetch(years: list[int], cache: RawCache, store: SeriesStore, fetcher) -> int:
    added = 0
    for y in years:
        now = datetime.now(UTC)
        body = fetcher.get(url(y))
        cache.put("treasury", body, url(y), "csv", now)
        rows = parse(body.decode("utf-8"))
        if rows.is_empty():
            continue
        added += store.append(DATASET, stamp_known_time(store, DATASET, rows, kt.treasury_par, now),
                              source="treasury.gov", retrieved_at=now)
    return added
