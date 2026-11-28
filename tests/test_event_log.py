from datetime import UTC, datetime, timedelta

from parallax.core.event_log import InMemoryEventLog
from parallax.core.events import Event, EventType


def test_replay_has_no_lookahead():
    log, t0 = InMemoryEventLog(), datetime(2026, 1, 1, tzinfo=UTC)
    log.append(Event(type=EventType.DATA_ARRIVED, event_time=t0, known_time=t0 + timedelta(days=2),
                     source="t", payload={}))
    assert log.replay(as_of=t0 + timedelta(days=1)) == []
    assert len(log.replay(as_of=t0 + timedelta(days=3))) == 1


def test_jsonl_log_persists_and_replays_point_in_time(tmp_path):
    from parallax.core.event_log import JsonlEventLog
    p, t0 = tmp_path / "events.jsonl", datetime(2026, 1, 1, tzinfo=UTC)
    JsonlEventLog(p).append(Event(type=EventType.DATA_ARRIVED, event_time=t0,
                                  known_time=t0 + timedelta(days=2), source="t", payload={"a": 1}))
    log = JsonlEventLog(p)                                   # fresh instance = restart
    assert log.replay(as_of=t0 + timedelta(days=1)) == []
    (ev,) = log.replay(as_of=t0 + timedelta(days=3))
    assert ev.payload == {"a": 1} and ev.type is EventType.DATA_ARRIVED


def test_no_broker_event_types_remain():
    names = {e.name for e in EventType}
    assert not names & {"ORDER_SUBMITTED", "FILL", "RECONCILIATION"}
    assert "TICKET_PROPOSED" in names
