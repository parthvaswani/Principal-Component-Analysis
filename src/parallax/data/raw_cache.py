"""Immutable raw-download cache. Every response body is kept, named by its SHA-256, read-only.

The manifest records every retrieval (url, time, hash), so any parsed number can be traced
back to the exact bytes it came from.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class RawRecord:
    source: str
    sha256: str
    path: Path
    url: str
    retrieved_at: datetime


class RawCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root) / "raw"

    def put(self, source: str, content: bytes, url: str, ext: str, retrieved_at: datetime) -> RawRecord:
        sha = hashlib.sha256(content).hexdigest()
        d = self.root / source
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{sha}.{ext}"
        if not path.exists():
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_bytes(content)
            os.chmod(tmp, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
            tmp.rename(path)
        with (self.root / "manifest.jsonl").open("a") as f:
            f.write(json.dumps({"source": source, "sha256": sha, "url": url, "ext": ext,
                                "retrieved_at": retrieved_at.isoformat(), "bytes": len(content)}) + "\n")
        return RawRecord(source, sha, path, url, retrieved_at)

    def get(self, source: str, sha256: str) -> bytes:
        (path,) = list((self.root / source).glob(f"{sha256}.*"))
        return path.read_bytes()
