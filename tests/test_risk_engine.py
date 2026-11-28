from pathlib import Path

import pytest

from parallax.risk.engine import RiskEngine
from parallax.risk.killswitch import KillSwitch
from parallax.risk.limits import Limits
from parallax.risk.types import Portfolio, TradeTicket

LIMITS = Limits.from_yaml(Path(__file__).parents[1] / "config" / "risk_limits.yaml")


@pytest.fixture
def engine(tmp_path):
    return RiskEngine(LIMITS, KillSwitch(tmp_path / "KILL"))


def flat_pf(nav=1_000_000.0, hwm=None):
    return Portfolio(cash=nav, high_water_mark=hwm or nav, day_start_nav=nav)


def test_small_order_with_thesis_approved(engine):
    d = engine.check(TradeTicket("NVDA", "buy", 100, 100.0, thesis_id="t1"), flat_pf())
    assert d.approved, d.reasons


def test_no_thesis_rejected(engine):
    d = engine.check(TradeTicket("NVDA", "buy", 100, 100.0), flat_pf())
    assert not d.approved and any("thesis" in r for r in d.reasons)


def test_single_name_limit(engine):
    d = engine.check(TradeTicket("NVDA", "buy", 10_000, 100.0, thesis_id="t1", red_team_done=True), flat_pf())
    assert not d.approved and any("single-name" in r for r in d.reasons)


def test_red_team_required_at_size(engine):
    d = engine.check(TradeTicket("NVDA", "buy", 500, 100.0, thesis_id="t1"), flat_pf())  # 5% NAV
    assert not d.approved and any("red-team" in r for r in d.reasons)


def test_hard_drawdown_halts_new_risk_but_allows_reduction(engine):
    pf = Portfolio(cash=0.0, positions={"NVDA": 1000}, prices={"NVDA": 90.0},
                   high_water_mark=100_000.0, day_start_nav=90_000.0)   # -10% from HWM
    assert not engine.check(TradeTicket("TSLA", "buy", 10, 100.0, thesis_id="t"), pf).approved
    assert engine.check(TradeTicket("NVDA", "sell", 500, 90.0), pf).approved


def test_kill_switch_blocks_new_risk(engine):
    engine.kill.engage("test")
    assert not engine.check(TradeTicket("NVDA", "buy", 10, 100.0, thesis_id="t"), flat_pf()).approved
