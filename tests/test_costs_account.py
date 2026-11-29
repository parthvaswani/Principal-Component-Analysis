"""Hand-computed costs and accounting for the simulated account (no broker anywhere)."""
from pathlib import Path

import numpy as np
import pytest

from parallax.backtest.account import SimAccount
from parallax.backtest.costs import CostModel, corwin_schultz, trailing_half_spread

C = CostModel(commission_per_share=0.005, commission_min=1.0, commission_max_pct=0.01, half_spread_floor_bps=2.0,
              spread_lookback_days=20, borrow_default_annual=0.005, borrow_overrides={"HTB": 0.10})


def test_cost_model_loads_repo_config():
    c = CostModel.from_yaml(Path(__file__).parents[1] / "config" / "costs.yaml")
    assert c.commission_min == 1.0 and c.borrow_default_annual == 0.005


@pytest.mark.parametrize("shares, price, expected", [
    (100, 10.0, 1.00),        # 0.50 per-share < $1 minimum
    (1000, 10.0, 5.00),       # per-share wins
    (1, 50.0, 0.50),          # minimum capped at 1% of a $50 trade
    (0, 10.0, 0.0),
    (-300, 10.0, 1.50),       # sells cost the same
])
def test_commission(shares, price, expected):
    assert C.commission(shares, price) == pytest.approx(expected)


def test_borrow_rates():
    assert C.borrow_rate("ANY") == 0.005 and C.borrow_rate("HTB") == 0.10


def test_scripted_trade_sequence_hand_computed():
    a = SimAccount(cash=15_000.0, costs=C, fractional=False)
    a.fill("A", +100, price=10.0, half_spread=0.001)          # buy at 10.01, commission 1.00
    assert a.cash == pytest.approx(15_000 - 1001.0 - 1.0)
    a.fill("B", -50, price=20.0, half_spread=0.001)           # short at 19.98, commission 1.00
    assert a.cash == pytest.approx(13_998.0 + 999.0 - 1.0)
    assert a.totals["commission"] == pytest.approx(2.0)
    assert a.totals["spread"] == pytest.approx(100 * 10 * 0.001 + 50 * 20 * 0.001)
    a.accrue_borrow({"A": 10.0, "B": 20.0})                   # only the short pays
    assert a.totals["borrow"] == pytest.approx(50 * 20 * 0.005 / 252)
    a.apply_actions(splits={"A": 2.0}, dividends={"B": 0.5})  # A splits 2:1; short B owes the dividend
    assert a.positions["A"] == 200 and a.positions["B"] == -50
    assert a.totals["dividends"] == pytest.approx(-25.0)
    nav = a.nav({"A": 5.0, "B": 20.0})
    assert nav == pytest.approx(a.cash + 200 * 5.0 - 50 * 20.0)


def test_whole_shares_only_when_not_fractional():
    a = SimAccount(cash=1000.0, costs=C, fractional=False)
    with pytest.raises(ValueError):
        a.fill("A", 1.5, price=10.0, half_spread=0.0)
    SimAccount(cash=1000.0, costs=C, fractional=True).fill("A", 1.5, price=10.0, half_spread=0.0)


def test_corwin_schultz_known_shape_and_nonnegative():
    h = np.array([10.2, 10.3, 10.25, 10.4])
    lo = np.array([9.9, 10.0, 10.05, 10.1])
    s = corwin_schultz(h, lo)
    assert np.isnan(s[0]) and (s[1:] >= 0).all()


def test_trailing_half_spread_uses_only_past_and_has_floor():
    rng = np.random.default_rng(0)
    c = 50 * np.exp(np.cumsum(rng.standard_normal(200) * 0.01))
    h, lo = c * (1 + rng.uniform(0, 0.01, 200)), c * (1 - rng.uniform(0, 0.01, 200))
    base = trailing_half_spread(h, lo, 20, 2.0)
    h2, lo2 = h.copy(), lo.copy()
    h2[150:] *= 1.5
    assert np.allclose(base[:150], trailing_half_spread(h2, lo2, 20, 2.0)[:150], equal_nan=True)
    assert np.nanmin(base) >= 2.0 / 1e4
