import json
from datetime import date
from pathlib import Path

import pytest

from parallax.fixed_income.bonds import (
    Bond,
    accrued,
    add_months,
    bill_bey,
    bill_price_from_discount,
    convexity,
    dv01,
    macaulay_duration,
    modified_duration,
    price_from_yield,
    settlement_date,
    yield_from_price,
)

AUCTIONS = json.loads((Path(__file__).parent / "fixtures" / "treasury_auctions.json").read_text())


@pytest.mark.parametrize("a", AUCTIONS, ids=[f"{a['security_term']}-{a['issue_date']}" for a in AUCTIONS])
def test_real_auction_price_matches_high_yield(a):
    """Treasury's published auction price for the high yield (FiscalData, public domain)."""
    b = Bond(coupon=float(a["int_rate"]) / 100, maturity=date.fromisoformat(a["maturity_date"]),
             dated=date.fromisoformat(a["dated_date"]))
    clean = price_from_yield(b, float(a["high_yield"]) / 100, date.fromisoformat(a["issue_date"]))
    assert clean == pytest.approx(float(a["price_per100"]), abs=1e-4)


def test_par_bond_prices_at_100_on_a_coupon_date():
    b = Bond(0.04, date(2034, 11, 15), date(2024, 11, 15))
    assert price_from_yield(b, 0.04, date(2024, 11, 15)) == pytest.approx(100.0, abs=1e-10)


def test_price_yield_round_trip_mid_period():
    b = Bond(0.0425, date(2034, 11, 15), date(2024, 11, 15))
    s = date(2025, 3, 7)
    y = yield_from_price(b, price_from_yield(b, 0.0471, s), s)
    assert y == pytest.approx(0.0471, abs=1e-10)


def test_accrued_act_act_icma():
    b = Bond(0.05, date(2034, 11, 15), date(2024, 11, 15))
    # 2024-11-15 -> 2025-05-15 is 181 days; 2025-01-15 is 61 days in
    assert accrued(b, date(2025, 1, 15)) == pytest.approx(2.5 * 61 / 181)


def test_end_of_month_schedule():
    assert add_months(date(2024, 12, 31), -6) == date(2024, 6, 30)
    assert add_months(date(2024, 6, 30), 6) == date(2024, 12, 31)
    assert add_months(date(2025, 2, 28), 6, eom=True) == date(2025, 8, 31)


def test_zero_coupon_duration_equals_maturity():
    b = Bond(0.0, date(2034, 11, 15), date(2024, 11, 15))
    s = date(2024, 11, 15)
    assert macaulay_duration(b, 0.04, s) == pytest.approx(10.0, abs=1e-9)


def test_analytic_dv01_and_convexity_match_finite_differences():
    b = Bond(0.0375, date(2044, 8, 15), date(2024, 8, 15))
    s, y, h = date(2025, 2, 3), 0.045, 1e-5
    p0 = price_from_yield(b, y, s) + accrued(b, s)
    pu, pd = (price_from_yield(b, y + d, s) + accrued(b, s) for d in (h, -h))
    assert dv01(b, y, s) == pytest.approx((pd - pu) / (2 * h) / 1e4, rel=1e-6)
    assert modified_duration(b, y, s) == pytest.approx((pd - pu) / (2 * h * p0), rel=1e-6)
    assert convexity(b, y, s) == pytest.approx((pu + pd - 2 * p0) / (h * h * p0), rel=1e-4)


def test_final_coupon_period_uses_money_market_formula():
    b = Bond(0.04, date(2025, 5, 15), date(2015, 5, 15))
    s = date(2025, 2, 14)
    w = (date(2025, 5, 15) - s).days / (date(2025, 5, 15) - date(2024, 11, 15)).days
    dirty = 102.0 / (1 + w * 0.045 / 2)
    assert price_from_yield(b, 0.045, s) + accrued(b, s) == pytest.approx(dirty)


def test_bills():
    p = bill_price_from_discount(0.05, 91)
    assert p == pytest.approx(100 * (1 - 0.05 * 91 / 360))
    assert bill_bey(p, 91) == pytest.approx((100 - p) / p * 365 / 91)


def test_settlement_is_next_fed_business_day():
    assert settlement_date(date(2024, 11, 27)) == date(2024, 11, 29)      # skips Thanksgiving
    assert settlement_date(date(2024, 10, 11)) == date(2024, 10, 15)      # skips Columbus Day


def test_street_convention_analytics_match_finite_differences():
    b = Bond(0.0375, date(2044, 8, 15), date(2024, 8, 15))
    s, y, h = date(2025, 2, 3), 0.045, 1e-5
    p0 = price_from_yield(b, y, s, "street") + accrued(b, s)
    pu, pd = (price_from_yield(b, y + d, s, "street") + accrued(b, s) for d in (h, -h))
    assert modified_duration(b, y, s, "street") == pytest.approx((pd - pu) / (2 * h * p0), rel=1e-6)
    assert convexity(b, y, s, "street") == pytest.approx((pu + pd - 2 * p0) / (h * h * p0), rel=1e-4)
    assert price_from_yield(b, y, s, "street") > price_from_yield(b, y, s)          # simple < compound discount
