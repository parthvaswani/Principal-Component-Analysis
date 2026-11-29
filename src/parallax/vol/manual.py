"""Hand-entered implied vols (e.g. swaption normal vols from a PUBLIC article or page).

Point-in-time by construction: known_time is always the moment of entry (the API takes no
known_time argument, so nothing can be backdated), the observation date cannot be in the future,
and a source note is required. Never enter anything from an employer.
"""
from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import polars as pl
import yaml

from parallax.data.series_store import SeriesStore

DATASET = "manual_vols"


class ManualVolError(ValueError):
    pass


def add_manual_vol(store: SeriesStore, instrument: str, vol_bp: float, obs_date: date, source: str,
                   now: datetime | None = None) -> int:
    now = now or datetime.now(UTC)
    if not source.strip():
        raise ManualVolError("a source is required (public article, page, or screen you can cite)")
    if not instrument.strip():
        raise ManualVolError("instrument required, e.g. 'swaption 1y10y'")
    if obs_date > now.date():
        raise ManualVolError("observation date is in the future")
    if not vol_bp > 0:
        raise ManualVolError("vol must be positive (normal vol in bp/year)")
    row = pl.DataFrame({"series": [f"{instrument.strip()}|normal_bp"], "obs_date": [obs_date],
                        "value": [float(vol_bp)], "known_time": [now]})
    return store.append(DATASET, row, source=source.strip(), retrieved_at=now)


def manual_vols(store: SeriesStore, ts: datetime) -> pl.DataFrame:
    """Latest entry per (instrument, obs_date) known by ts, with its source."""
    h = store.history(DATASET).filter(pl.col("known_time") <= ts)
    if h.is_empty():
        return h
    return (h.sort(["known_time", "vintage"]).group_by(["series", "obs_date"], maintain_order=True).last()
            .with_columns(pl.col("series").str.split("|").list.get(0).alias("instrument")).sort("obs_date"))


def import_yaml(store: SeriesStore, path: str | Path, now: datetime | None = None) -> int:
    """Entries: [{instrument, vol_bp, obs_date, source}]. Each is known from the moment of import."""
    n = 0
    for e in yaml.safe_load(Path(path).read_text()) or []:
        d = e["obs_date"] if isinstance(e["obs_date"], date) else date.fromisoformat(str(e["obs_date"]))
        n += add_manual_vol(store, e["instrument"], float(e["vol_bp"]), d, e["source"], now)
    return n
