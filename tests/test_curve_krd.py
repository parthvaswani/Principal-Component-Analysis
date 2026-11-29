from datetime import date

import numpy as np
import pytest

from parallax.fixed_income.bonds import Bond, accrued, add_months
from parallax.fixed_income.curve import (
    KEY_TENORS,
    build_curve,
    effective_duration,
    key_rate_durations,
    price_on_curve,
)

TEN = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])
PAR = np.array([4.40, 4.35, 4.20, 4.10, 4.12, 4.25, 4.38, 4.50, 4.80, 4.70]) / 100
S = date(2024, 11, 15)


def test_par_bonds_reprice_to_100_off_the_curve():
    c = build_curve(TEN, PAR)
    for n in (1, 4, 10, 20, 60):                                  # semiannual nodes
        y = float(c.par_at(n / 2))
        b = Bond(y, add_months(S, 6 * n), S)
        assert price_on_curve(b, S, c) == pytest.approx(100.0, abs=1e-9)


def test_discount_factors_decrease_and_forwards_are_finite():
    c = build_curve(TEN, PAR)
    t = np.linspace(0.1, 30, 300)
    d = np.array([c.discount(x) for x in t])
    assert (np.diff(d) < 0).all() and d[0] < 1
    f = np.array([c.forward(x, x + 0.5) for x in t[:-2]])
    assert np.isfinite(f).all() and (np.abs(np.diff(f)) < 0.01).all()


def test_flat_curve_zero_rates_equal_par():
    c = build_curve(TEN, np.full(10, 0.04))
    assert c.zero(7.0) == pytest.approx(0.04, abs=1e-12)


def test_key_rate_durations_sum_to_effective_duration():
    c = build_curve(TEN, PAR)
    b = Bond(0.0425, date(2034, 11, 15), S)
    s = date(2025, 1, 10)
    krd = key_rate_durations(b, s, c)
    assert set(krd) == set(KEY_TENORS)
    assert sum(krd.values()) == pytest.approx(effective_duration(b, s, c), rel=1e-4)


def test_five_year_bond_has_no_long_end_key_rate_exposure():
    c = build_curve(TEN, PAR)
    krd = key_rate_durations(Bond(0.04, date(2029, 11, 15), S), S, c)
    assert krd[10] == pytest.approx(0.0, abs=1e-6) and krd[20] == krd[30] == pytest.approx(0.0, abs=1e-9)
    assert max(krd, key=krd.get) == 5


def test_price_on_curve_is_dirty_and_consistent_with_accrued():
    c = build_curve(TEN, PAR)
    b = Bond(0.05, date(2030, 5, 15), date(2020, 5, 15))
    s = date(2025, 2, 3)
    assert price_on_curve(b, s, c) > accrued(b, s)


def test_triangular_bumps_partition_unity():
    from parallax.fixed_income.curve import _tri
    t = np.linspace(0, 35, 701)
    assert np.allclose(sum(_tri(i)(t) for i in range(len(KEY_TENORS))), 1.0)
