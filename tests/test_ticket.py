import csv
import io
from datetime import UTC, datetime

import pytest

from parallax.core.event_log import InMemoryEventLog
from parallax.core.events import EventType
from parallax.pm.tickets import CSV_FIELDS, propose_ticket, to_csv, to_text
from parallax.risk.engine import RiskEngine
from parallax.risk.killswitch import KillSwitch
from parallax.risk.limits import Limits
from parallax.risk.types import Portfolio, TradeTicket

AS_OF = datetime(2026, 11, 27, 21, 0, tzinfo=UTC)
LIMITS = Limits(max_single_name_pct=0.08, max_gross_pct=1.5, max_net_pct_abs=0.2,
                max_daily_loss_pct=0.02, dd_soft_pct=0.05, dd_hard_pct=0.075,
                soft_gross_multiplier=0.5, red_team_required_above_pct=0.03,
                max_adv_participation=0.05)


def _t(**kw):
    base = dict(symbol="MBLY", side="buy", qty=10, ref_price=12.0, thesis_id="t1",
                rationale="PCA residual z=-2.3 vs AV peers", as_of=AS_OF)
    return TradeTicket(**{**base, **kw})


def test_ticket_requires_caveats():
    with pytest.raises(ValueError):
        _t(caveats=())


def test_default_caveats_say_pm_places_trade():
    assert any("you place" in c.lower() for c in _t().caveats)


@pytest.mark.parametrize("bad", [dict(qty=0), dict(qty=-5), dict(ref_price=0), dict(side="short"),
                                 dict(symbol="")])
def test_ticket_rejects_invalid_fields(bad):
    with pytest.raises(ValueError):
        _t(**bad)


def test_as_of_must_be_timezone_aware():
    with pytest.raises(ValueError):
        _t(as_of=datetime(2026, 11, 27))


def test_text_export_is_deterministic_and_manual():
    a, b = to_text(_t()), to_text(_t())
    assert a == b
    assert "MBLY" in a and "BUY" in a and "2026-11-27" in a
    assert "manually" in a.lower()


def test_export_requires_as_of():
    with pytest.raises(ValueError):
        to_text(_t(as_of=None))


def test_csv_export_columns():
    rows = list(csv.DictReader(io.StringIO(to_csv([_t(), _t(symbol="AUR", side="sell")]))))
    assert list(rows[0].keys()) == CSV_FIELDS
    assert [r["symbol"] for r in rows] == ["MBLY", "AUR"]


def test_propose_logs_decision_and_does_not_mutate_book(tmp_path):
    log, pf = InMemoryEventLog(), Portfolio(cash=15_000.0, high_water_mark=15_000.0, day_start_nav=15_000.0)
    engine = RiskEngine(LIMITS, KillSwitch(tmp_path / "KILL"))
    d = propose_ticket(_t(), engine, pf, log)
    assert d.approved, d.reasons
    assert pf.positions == {} and pf.cash == 15_000.0
    (ev,) = log.replay()
    assert ev.type is EventType.TICKET_PROPOSED
    assert ev.payload["approved"] is True and ev.payload["ticket"]["symbol"] == "MBLY"


def test_propose_logs_rejections_too(tmp_path):
    log, pf = InMemoryEventLog(), Portfolio(cash=15_000.0, high_water_mark=15_000.0, day_start_nav=15_000.0)
    engine = RiskEngine(LIMITS, KillSwitch(tmp_path / "KILL"))
    d = propose_ticket(_t(qty=500), engine, pf, log)          # $6k = 40% NAV
    assert not d.approved
    assert log.replay()[0].payload["approved"] is False
