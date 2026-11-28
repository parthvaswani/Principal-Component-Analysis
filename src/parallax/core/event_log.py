"""Append-only event log. In-memory for tests, JSONL file for local use, Postgres optional."""
from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Protocol

from .events import Event, EventType


class EventLog(Protocol):
    def append(self, event: Event) -> None: ...
    def replay(self, as_of: datetime | None = None,
               types: Iterable[EventType] | None = None) -> list[Event]: ...


def _filter(events: Iterable[Event], as_of, types) -> list[Event]:
    wanted = set(types) if types else None
    out = [e for e in events
           if (as_of is None or e.known_time <= as_of)       # no look-ahead
           and (wanted is None or e.type in wanted)]
    return sorted(out, key=lambda e: e.known_time)


class InMemoryEventLog:
    def __init__(self) -> None:
        self._events: list[Event] = []

    def append(self, event: Event) -> None:
        self._events.append(event)

    def replay(self, as_of=None, types=None) -> list[Event]:
        return _filter(self._events, as_of, types)


class JsonlEventLog:
    """One JSON event per line, opened in append mode only. Survives restarts."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, event: Event) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(event.model_dump_json() + "\n")

    def replay(self, as_of=None, types=None) -> list[Event]:
        if not self.path.exists():
            return []
        lines = self.path.read_text().splitlines()
        return _filter((Event.model_validate_json(x) for x in lines if x.strip()), as_of, types)


class PostgresEventLog:
    def __init__(self, dsn: str) -> None:
        import psycopg
        self._conn = psycopg.connect(dsn, autocommit=True)

    def append(self, event: Event) -> None:
        self._conn.execute(
            "INSERT INTO events (id, type, event_time, known_time, recorded_time, source, payload) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s)",
            (event.id, event.type.value, event.event_time, event.known_time,
             event.recorded_time, event.source, event.model_dump_json(include={"payload"})),
        )

    def replay(self, as_of=None, types=None) -> list[Event]:
        raise NotImplementedError("TODO: SELECT ... WHERE known_time <= as_of ORDER BY known_time")
