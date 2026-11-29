import numpy as np
import pytest

from parallax.vol.realized import close_to_close, ewma, garman_klass, normal_vol_bp, parkinson


def _gbm_ohlc(days=3000, sigma=0.2, steps=390, seed=0):
    rng = np.random.default_rng(seed)
    dt = 1 / (252 * steps)
    inc = rng.standard_normal((days, steps)) * sigma * np.sqrt(dt) - 0.5 * sigma ** 2 * dt
    paths = 100 * np.exp(np.cumsum(inc.reshape(-1)))
    p = paths.reshape(days, steps)
    o = np.concatenate([[100.0], p[:-1, -1]])
    h = np.maximum(p.max(axis=1), o)
    lo = np.minimum(p.min(axis=1), o)
    return o, h, lo, p[:, -1]


@pytest.mark.parametrize("est", ["cc", "park", "gk", "ewma"])
def test_estimators_recover_constant_vol(est):
    o, h, lo, c = _gbm_ohlc()
    if est == "cc":
        v = close_to_close(c, 2000)
    elif est == "park":
        v = parkinson(h, lo, 2000)
    elif est == "gk":
        v = garman_klass(o, h, lo, c, 2000)
    else:                     # EWMA(0.94) averages ~33 days, so one reading is noisy: check its average
        v = ewma(c)
        assert float(np.nanmean(v[100:])) == pytest.approx(0.2, rel=0.05)
        return
    assert v[-1] == pytest.approx(0.2, rel=0.08)


def test_normal_vol_bp_recovers_yield_vol():
    rng = np.random.default_rng(1)
    y = 4.0 + np.cumsum(rng.standard_normal(5000) * 0.80 / np.sqrt(252))   # 80bp/yr, yields in percent
    assert normal_vol_bp(y, 4000)[-1] == pytest.approx(80.0, rel=0.05)


def test_trailing_windows_ignore_the_future():
    o, h, lo, c = _gbm_ohlc(days=600)
    a = (close_to_close(c, 60), parkinson(h, lo, 60), garman_klass(o, h, lo, c, 60), ewma(c))
    c2, h2, lo2 = c.copy(), h.copy(), lo.copy()
    c2[400:] *= 2; h2[400:] *= 3; lo2[400:] *= 0.5
    b = (close_to_close(c2, 60), parkinson(h2, lo2, 60), garman_klass(o, h2, lo2, c2, 60), ewma(c2))
    for x, y in zip(a, b, strict=True):
        assert np.allclose(x[:400], y[:400], equal_nan=True)


def test_leading_values_are_nan_until_window_is_full():
    c = 100 * np.exp(np.cumsum(np.random.default_rng(2).standard_normal(100) * 0.01))
    v = close_to_close(c, 20)
    assert np.isnan(v[:20]).all() and np.isfinite(v[20:]).all()
