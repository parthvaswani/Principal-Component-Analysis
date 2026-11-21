"""Append-only event log. In-memory for tests/backtests, Postgres for live."""
from __future__ import annotations

from datetime import datetime
from typing import Iterable, Protocol

from .events import Event, EventType


class EventLog(Protocol):
    def append(self, event: Event) -> None: ...
    def replay(self, as_of: datetime | None = None,
               types: Iterable[EventType] | None = None) -> list[Event]: ...


class InMemoryEventLog:
    def __init__(self) -> None:
        self._events: list[Event] = []

    def append(self, event: Event) -> None:
        self._events.append(event)

    def replay(self, as_of=None, types=None) -> list[Event]:
        wanted = set(types) if types else None
        out = [e for e in self._events
               if (as_of is None or e.known_time <= as_of)       # no look-ahead
               and (wanted is None or e.type in wanted)]
        return sorted(out, key=lambda e: e.known_time)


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
