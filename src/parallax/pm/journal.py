"""Decision journal: log WHY you sized/overrode, before outcomes are known."""
from __future__ import annotations

from datetime import UTC, datetime

from parallax.core.event_log import EventLog
from parallax.core.events import Event, EventType


def record(log: EventLog, ticker: str, action: str, rationale: str, overrode_agent: bool = False) -> None:
    now = datetime.now(UTC)
    log.append(Event(type=EventType.PM_DECISION, event_time=now, known_time=now, source="pm",
                     payload={"ticker": ticker, "action": action, "rationale": rationale,
                              "overrode_agent": overrode_agent}))


def override_red_team(log: EventLog, thesis_id: str, ticker: str, reason: str) -> None:
    """PM overrides a red-team 'reject'. Requires a written reason; the override is permanent record."""
    if len(reason.strip()) < 10:
        raise ValueError("an override needs a written reason (at least a sentence)")
    now = datetime.now(UTC)
    log.append(Event(type=EventType.PM_DECISION, event_time=now, known_time=now, source="pm",
                     payload={"action": "override_red_team", "thesis_id": thesis_id, "ticker": ticker,
                              "rationale": reason.strip(), "overrode_agent": True}))


def decision(log: EventLog, action: str, ticker: str, rationale: str, direction: str | None = None,
             ref: str | None = None, at: datetime | None = None, extra: dict | None = None) -> None:
    """A journal entry written BEFORE the outcome is known. Rationale required."""
    if len(rationale.strip()) < 10:
        raise ValueError("write the reason (at least a sentence) before the outcome is known")
    at = at or datetime.now(UTC)
    log.append(Event(type=EventType.PM_DECISION, event_time=at, known_time=at, source="pm",
                     payload={"action": action, "ticker": ticker, "rationale": rationale.strip(),
                              "direction": direction, "ref": ref, "overrode_agent": action == "override_red_team",
                              **(extra or {})}))


def outcome_review(log: EventLog, store, now: datetime, horizons: tuple[int, ...] = (5, 21, 63)):
    """EX-POST: each decision's subsequent return over N sessions, from the close known at decision time.
    Uses prices that arrived later on purpose; for learning, never as a signal input."""
    import polars as pl

    from parallax.signals.returns import raw_panel
    rows = []
    for e in log.replay(types=[EventType.PM_DECISION]):
        t = e.payload.get("ticker")
        if not t:
            continue
        w = raw_panel(store, [t], now, "close").drop_nulls()
        dates, closes = w["obs_date"].to_list(), w[t].to_list()
        known = [i for i, d in enumerate(dates) if d <= e.known_time.date()]
        row = {"time": e.known_time, "action": e.payload.get("action"), "ticker": t,
               "direction": e.payload.get("direction"), "rationale": e.payload.get("rationale")}
        sign = {"long": 1, "short": -1}.get(e.payload.get("direction"))
        for h in horizons:
            r = None
            if known and known[-1] + h < len(closes):
                i0 = known[-1]
                r = closes[i0 + h] / closes[i0] - 1
            row[f"EXPOST_ret_{h}d"] = r
            row[f"EXPOST_dir_ret_{h}d"] = None if r is None or sign is None else sign * r
        rows.append(row)
    schema = {"time": pl.Datetime("us", "UTC"), "action": pl.Utf8, "ticker": pl.Utf8, "direction": pl.Utf8,
              "rationale": pl.Utf8, **{f"EXPOST_{k}_{h}d": pl.Float64 for h in horizons for k in ("ret", "dir_ret")}}
    return pl.DataFrame(rows, schema=schema)
