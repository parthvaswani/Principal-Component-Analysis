import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import norm

from parallax.vol.implied import implied_vol, implied_vol_detail
from parallax.vol.pricing import (
    bachelier,
    bachelier_greeks,
    black76,
    black76_greeks,
    bsm,
    lognormal_to_normal,
    normal_to_lognormal,
)


# ---------------------------------------------------------------- textbook values (Hull)
def test_black76_hull_futures_put():
    T = 4 / 12
    assert black76(20, 20, 0.25, T, math.exp(-0.09 * T), "put") == pytest.approx(1.12, abs=0.005)


def test_bsm_hull_example():
    assert bsm(42, 40, 0.10, 0.0, 0.20, 0.5, "call") == pytest.approx(4.76, abs=0.005)
    assert bsm(42, 40, 0.10, 0.0, 0.20, 0.5, "put") == pytest.approx(0.81, abs=0.005)


# ---------------------------------------------------------------- Bachelier
def test_bachelier_matches_numerical_integration():
    F, K, s, T, df = 100.0, 103.0, 8.0, 0.75, 0.97
    sd = s * math.sqrt(T)
    num = quad(lambda x: max(F + sd * x - K, 0.0) * norm.pdf(x), -12, 12)[0] * df
    assert bachelier(F, K, s, T, df, "call") == pytest.approx(num, rel=1e-8)


def test_bachelier_atm_and_parity_and_zero_vol():
    F, s, T = 0.04, 0.01, 2.0
    assert bachelier(F, F, s, T) == pytest.approx(s * math.sqrt(T / (2 * math.pi)))
    for K in (0.02, 0.04, 0.06):
        assert bachelier(F, K, s, T, 0.9, "call") - bachelier(F, K, s, T, 0.9, "put") == pytest.approx(0.9 * (F - K))
    assert bachelier(F, 0.03, 0.0, T) == pytest.approx(0.01)


# ---------------------------------------------------------------- parity / limits for Black
def test_black76_parity_and_zero_vol():
    for K in (80, 100, 120):
        c, p = black76(100, K, 0.2, 1.0, 0.95, "call"), black76(100, K, 0.2, 1.0, 0.95, "put")
        assert c - p == pytest.approx(0.95 * (100 - K))
    assert black76(100, 90, 0.0, 1.0, 1.0, "call") == pytest.approx(10.0)


# ---------------------------------------------------------------- greeks vs finite differences
@pytest.mark.parametrize("model", ["bachelier", "black"])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(model, kind):
    F, K, T, df = 100.0, 95.0, 0.6, 0.98
    s = 9.0 if model == "bachelier" else 0.22
    price = (lambda f, v, t: bachelier(f, K, v, t, df, kind)) if model == "bachelier" else \
            (lambda f, v, t: black76(f, K, v, t, df, kind))
    g = (bachelier_greeks if model == "bachelier" else black76_greeks)(F, K, s, T, df, kind)
    h = 1e-4
    assert g["delta"] == pytest.approx((price(F + h, s, T) - price(F - h, s, T)) / (2 * h), rel=1e-6)
    assert g["gamma"] == pytest.approx((price(F + h, s, T) - 2 * price(F, s, T) + price(F - h, s, T)) / h ** 2,
                                       rel=1e-3)
    assert g["vega"] == pytest.approx((price(F, s + h, T) - price(F, s - h, T)) / (2 * h), rel=1e-6)
    assert g["theta"] == pytest.approx(-(price(F, s, T + h) - price(F, s, T - h)) / (2 * h), rel=1e-6)


# ---------------------------------------------------------------- implied vol
@pytest.mark.parametrize("K", [60.0, 85.0, 100.0, 115.0, 150.0])
@pytest.mark.parametrize("T", [0.05, 0.5, 5.0])
def test_black_implied_round_trip(K, T):
    for s in (0.05, 0.3, 1.0):
        for kind in ("call", "put"):
            p = black76(100.0, K, s, T, 0.96, kind)
            intrinsic = 0.96 * max((100.0 - K) if kind == "call" else (K - 100.0), 0.0)
            if p - intrinsic < 1e-10:          # time value below double precision: vol is unrecoverable
                continue
            assert implied_vol(p, 100.0, K, T, 0.96, kind, "black") == pytest.approx(s, rel=1e-7)


@pytest.mark.parametrize("K", [0.01, 0.03, 0.04, 0.05, 0.08])
def test_bachelier_implied_round_trip(K):
    for s in (0.002, 0.008, 0.02):
        for kind in ("call", "put"):
            p = bachelier(0.04, K, s, 1.5, 0.95, kind)
            intrinsic = 0.95 * max((0.04 - K) if kind == "call" else (K - 0.04), 0.0)
            if p - intrinsic < 1e-12:          # time value below double precision: vol is unrecoverable
                continue
            assert implied_vol(p, 0.04, K, 1.5, 0.95, kind, "bachelier") == pytest.approx(s, rel=1e-7)


def test_arbitrage_violations_return_nan_with_reason():
    v, why = implied_vol_detail(5.0, 100.0, 90.0, 1.0, 1.0, "call", "black")      # below intrinsic 10
    assert math.isnan(v) and "intrinsic" in why
    v, why = implied_vol_detail(101.0, 100.0, 90.0, 1.0, 1.0, "call", "black")    # above forward
    assert math.isnan(v) and "upper" in why
    v, why = implied_vol_detail(10.0, 100.0, 90.0, 1.0, 1.0, "call", "black")     # exactly intrinsic
    assert v == 0.0 and "intrinsic" in why


def test_deep_otm_round_trip_and_unresolvable_tiny_price():
    p = black76(100.0, 150.0, 0.25, 0.25, 1.0, "call")                 # deep OTM, small but resolvable
    assert 0 < p < 0.01
    assert implied_vol(p, 100.0, 150.0, 0.25, 1.0, "call", "black") == pytest.approx(0.25, rel=1e-6)
    v, why = implied_vol_detail(1e-16, 100.0, 400.0, 0.25, 1.0, "call", "black")
    assert math.isnan(v) and "too small" in why


# ---------------------------------------------------------------- normal <-> lognormal
def test_vol_conversion_round_trip_and_atm_rule():
    F, T = 0.04, 1.0
    for K in (0.03, 0.04, 0.05):
        sn = normal_to_lognormal(0.008, F, K, T)
        assert lognormal_to_normal(sn, F, K, T) == pytest.approx(0.008, rel=1e-8)
        assert bachelier(F, K, 0.008, T) == pytest.approx(black76(F, K, sn, T), rel=1e-8)
    assert lognormal_to_normal(0.2, 100.0, 100.0, 0.1) == pytest.approx(0.2 * 100.0, rel=0.01)


def test_vectorised_inputs():
    K = np.array([90.0, 100.0, 110.0])
    out = black76(100.0, K, 0.2, 1.0, 1.0, "call")
    assert out.shape == (3,) and (np.diff(out) < 0).all()


def test_tiny_otm_price_is_never_reported_as_zero_vol():
    for p in (5e-13, 5e-12, 5e-11):                                   # positive, OTM, below solvable precision
        v, why = implied_vol_detail(p, 90.0, 70.0, 14 / 365, 1.0, "put", "black")
        assert v != 0.0 and (math.isnan(v) or v > 0)
