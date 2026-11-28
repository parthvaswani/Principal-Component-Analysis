"""Hypothesis registry: every parameter combination you try gets logged, forever.

Why: if you try 40 window/k combos and report the best, its Sharpe is mostly selection bias.
The trial count is what lets you deflate it later. So the log is append-only and hash-chained:
editing or deleting an old line makes verify() fail.
"""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GENESIS = "0" * 64


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def params_hash(params: dict[str, Any]) -> str:
    return hashlib.sha256(_canon(params).encode()).hexdigest()


def _row_hash(row: dict[str, Any]) -> str:
    body = {k: v for k, v in row.items() if k != "hash"}
    return hashlib.sha256(_canon(body).encode()).hexdigest()


class HypothesisRegistry:
    def __init__(self, path: str | Path = "state/hypotheses.jsonl") -> None:
        self.path = Path(path)

    def rows(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()]

    def register(self, name: str, params: dict[str, Any], dataset: str = "", note: str = "") -> dict[str, Any]:
        _canon(params)                                   # raises TypeError if not JSON-serializable
        rows = self.rows()
        row = {"id": len(rows) + 1, "ts": datetime.now(UTC).isoformat(), "name": name,
               "params": params, "params_sha256": params_hash(params), "dataset": dataset,
               "note": note, "prev": rows[-1]["hash"] if rows else GENESIS}
        row["hash"] = _row_hash(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(_canon(row) + "\n")
        return row

    def count(self) -> int:
        return len(self.rows())

    def trials(self, name: str, params: dict[str, Any] | None = None) -> int:
        h = params_hash(params) if params is not None else None
        return sum(1 for r in self.rows() if r["name"] == name and (h is None or r["params_sha256"] == h))

    def verify(self) -> bool:
        prev = GENESIS
        for i, r in enumerate(self.rows(), start=1):
            if r.get("id") != i or r.get("prev") != prev or r.get("hash") != _row_hash(r):
                return False
            if r["params_sha256"] != params_hash(r["params"]):
                return False
            prev = r["hash"]
        return True
