from datetime import datetime, timedelta, timezone

from parallax.core.event_log import InMemoryEventLog
from parallax.core.events import Event, EventType


def test_replay_has_no_lookahead():
    log, t0 = InMemoryEventLog(), datetime(2026, 1, 1, tzinfo=timezone.utc)
    log.append(Event(type=EventType.DATA_ARRIVED, event_time=t0, known_time=t0 + timedelta(days=2),
                     source="t", payload={}))
    assert log.replay(as_of=t0 + timedelta(days=1)) == []
    assert len(log.replay(as_of=t0 + timedelta(days=3))) == 1
