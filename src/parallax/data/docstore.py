"""Persistent point-in-time document store (Parquet). Research code reads documents only via as_of()."""
from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

import polars as pl

from .pit_store import Doc

SCHEMA = {"doc_id": pl.Utf8, "ticker": pl.Utf8, "kind": pl.Utf8, "known_time": pl.Datetime("us", "UTC"),
          "body": pl.Utf8, "section": pl.Utf8, "title": pl.Utf8, "url": pl.Utf8}


class DocStore:
    def __init__(self, root: str | Path) -> None:
        self.path = Path(root) / "docs" / "documents.parquet"

    def _df(self) -> pl.DataFrame:
        return pl.read_parquet(self.path) if self.path.exists() else pl.DataFrame(schema=SCHEMA)

    def add(self, docs: list[Doc]) -> int:
        old = self._df()
        have = set(old["doc_id"].to_list())
        new = [d for d in docs if d.doc_id not in have]
        new = list({d.doc_id: d for d in new}.values())
        if not new:
            return 0
        df = pl.DataFrame([{k: getattr(d, k) for k in SCHEMA} for d in new], schema=SCHEMA)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        pl.concat([old, df]).write_parquet(tmp)
        os.replace(tmp, self.path)
        return len(new)

    def as_of(self, ticker: str, ts: datetime, kinds: list[str] | None = None) -> list[Doc]:
        df = self._df().filter((pl.col("ticker") == ticker) & (pl.col("known_time") <= ts))
        if kinds:
            df = df.filter(pl.col("kind").is_in(kinds))
        return [Doc(**r) for r in df.sort(["known_time", "doc_id"]).iter_rows(named=True)]

    def summary(self) -> pl.DataFrame:
        df = self._df()
        if df.is_empty():
            return df
        return df.group_by(["ticker", "kind"]).agg(pl.len().alias("docs"), pl.col("known_time").max().alias("latest"))\
            .sort(["ticker", "kind"])
