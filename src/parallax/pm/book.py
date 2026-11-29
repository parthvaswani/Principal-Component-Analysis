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


def save_book(path: str | Path, pf: Portfolio) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump({
        "cash": float(pf.cash), "positions": {k: float(v) for k, v in pf.positions.items()},
        "prices": {k: float(v) for k, v in pf.prices.items()}, "high_water_mark": float(pf.high_water_mark),
        "day_start_nav": float(pf.day_start_nav)}, sort_keys=True))


def book_diff(old: Portfolio, new: Portfolio) -> dict:
    d: dict = {}
    if old.cash != new.cash:
        d["cash"] = (old.cash, new.cash)
    for s in sorted(set(old.positions) | set(new.positions)):
        a, b = old.positions.get(s, 0.0), new.positions.get(s, 0.0)
        if a != b:
            d[s] = (a, b)
    return d


def update_book(path: str | Path, new: Portfolio, log) -> dict:
    """PM-entered book update: validate, save, and log a BOOK_SNAPSHOT with what changed."""
    import math
    from datetime import UTC, datetime

    from parallax.core.events import Event, EventType
    nums = [new.cash, new.high_water_mark, new.day_start_nav, *new.positions.values(), *new.prices.values()]
    if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in nums):
        raise ValueError("book values must be finite numbers")
    if any(p <= 0 for p in new.prices.values()):
        raise ValueError("prices must be positive")
    old = load_book(path) if Path(path).exists() else Portfolio(cash=0.0)
    diff = book_diff(old, new)
    save_book(path, new)
    now = datetime.now(UTC)
    log.append(Event(type=EventType.BOOK_SNAPSHOT, event_time=now, known_time=now, source="pm",
                     payload={"diff": {k: list(v) for k, v in diff.items()}, "nav": new.nav,
                              "positions": dict(new.positions), "cash": new.cash}))
    return diff
