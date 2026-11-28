"""Point-in-time time-series store on Parquet.

One file per dataset, long format:
    series, obs_date, value, known_time, retrieved_at, source, vintage

- Rows are only ever appended. A changed value for an existing (series, obs_date) becomes a new
  vintage; the old one stays.
- as_of(ts) returns, per (series, obs_date), the latest vintage with known_time <= ts.
  That is the only way research code should read data.
"""
from __future__ import annotations

import os
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path

import polars as pl

SCHEMA = {"series": pl.Utf8, "obs_date": pl.Date, "value": pl.Float64,
          "known_time": pl.Datetime("us", "UTC"), "retrieved_at": pl.Datetime("us", "UTC"),
          "source": pl.Utf8, "vintage": pl.Int64}
KEY = ["series", "obs_date"]


def _empty() -> pl.DataFrame:
    return pl.DataFrame(schema=SCHEMA)


class SeriesStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root) / "pit"

    def _path(self, dataset: str) -> Path:
        return self.root / f"{dataset}.parquet"

    def datasets(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.parquet")) if self.root.exists() else []

    def history(self, dataset: str) -> pl.DataFrame:
        p = self._path(dataset)
        return pl.read_parquet(p) if p.exists() else _empty()

    def append(self, dataset: str, rows: pl.DataFrame, source: str, retrieved_at: datetime) -> int:
        """Append rows (series, obs_date, value, known_time). Returns the number of new rows."""
        if rows.is_empty():
            return 0
        new = rows.select(
            pl.col("series").cast(pl.Utf8), pl.col("obs_date").cast(pl.Date), pl.col("value").cast(pl.Float64),
            pl.col("known_time").cast(pl.Datetime("us", "UTC")),
        ).unique(maintain_order=True)
        old = self.history(dataset)
        # 1) drop rows we already hold exactly (same value, same known_time)
        new = new.join(old.select([*KEY, "value", "known_time"]), on=[*KEY, "value", "known_time"], how="anti")
        # 2) within each key, in known_time order, keep only rows whose value differs from the
        #    previous one (the previous one being our latest stored vintage for the first row)
        latest = (old.sort(["known_time", "vintage"]).group_by(KEY).agg(
            pl.col("value").last().alias("_last"), pl.col("vintage").max().alias("_v")))
        j = (new.sort([*KEY, "known_time"]).join(latest, on=KEY, how="left")
             .with_columns(pl.col("value").shift(1).over(KEY).fill_null(pl.col("_last")).alias("_prev"))
             .filter(pl.col("_prev").is_null() | (pl.col("_prev") != pl.col("value"))))
        if j.is_empty():
            return 0
        add = j.with_columns(
            (pl.col("_v").fill_null(0) + pl.int_range(1, pl.len() + 1).over(KEY)).alias("vintage"),
            pl.lit(retrieved_at).cast(pl.Datetime("us", "UTC")).alias("retrieved_at"),
            pl.lit(source).alias("source"),
        ).select(list(SCHEMA))
        out = pl.concat([old, add])
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = self._path(dataset).with_suffix(".parquet.tmp")
        out.write_parquet(tmp)
        os.replace(tmp, self._path(dataset))
        return add.height

    def as_of(self, dataset: str, ts: datetime, series: list[str] | None = None,
              start: date | None = None, end: date | None = None) -> pl.DataFrame:
        h = self.history(dataset).filter(pl.col("known_time") <= ts)
        if series is not None:
            h = h.filter(pl.col("series").is_in(series))
        if start is not None:
            h = h.filter(pl.col("obs_date") >= start)
        if end is not None:
            h = h.filter(pl.col("obs_date") <= end)
        return (h.sort(["known_time", "vintage"]).group_by(KEY, maintain_order=True).last()
                .select("series", "obs_date", "value", "known_time", "vintage").sort(KEY))

    def wide(self, dataset: str, ts: datetime, series: list[str] | None = None) -> pl.DataFrame:
        a = self.as_of(dataset, ts, series)
        if a.is_empty():
            return pl.DataFrame({"obs_date": []}, schema={"obs_date": pl.Date})
        w = a.pivot(on="series", index="obs_date", values="value").sort("obs_date")
        return w.select(["obs_date", *sorted(c for c in w.columns if c != "obs_date")])


def stamp_known_time(store: SeriesStore, dataset: str, rows: pl.DataFrame,
                     rule: Callable[[date], datetime], retrieved_at: datetime) -> pl.DataFrame:
    """Assign known_time to freshly downloaded rows (series, obs_date, value).

    - First time we see (series, obs_date), or same value as before: the publication rule.
      ASSUMPTION for backfills: the value we download today equals what was first published.
    - A value that differs from what we already hold: we only learned it at retrieved_at.
    """
    latest = (store.history(dataset).sort(["known_time", "vintage"]).group_by(KEY)
              .agg(pl.col("value").last().alias("_last")))
    j = rows.with_columns(pl.col("obs_date").cast(pl.Date)).join(latest, on=KEY, how="left")
    rule_kt = pl.col("obs_date").map_elements(rule, return_dtype=pl.Datetime("us", "UTC"))
    revised = pl.col("_last").is_not_null() & (pl.col("_last") != pl.col("value"))
    return j.with_columns(
        pl.when(revised).then(pl.lit(retrieved_at).cast(pl.Datetime("us", "UTC"))).otherwise(rule_kt)
        .alias("known_time")).drop("_last")
