"""The PM's book, typed in by the PM from their broker statement. Never read from a broker API."""
from __future__ import annotations

from pathlib import Path

import yaml

from parallax.risk.types import Portfolio


def load_book(path: str | Path) -> Portfolio:
    d = yaml.safe_load(Path(path).read_text()) or {}
    return Portfolio(cash=float(d.get("cash", 0.0)),
                     positions={k: float(v) for k, v in (d.get("positions") or {}).items()},
                     prices={k: float(v) for k, v in (d.get("prices") or {}).items()},
                     high_water_mark=float(d.get("high_water_mark", 0.0)),
                     day_start_nav=float(d.get("day_start_nav", 0.0)))
