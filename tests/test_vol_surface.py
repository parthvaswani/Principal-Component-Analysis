import math
from datetime import UTC, date, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from parallax.data.calendar import ET
from parallax.data.series_store import SeriesStore
from parallax.vol.manual import ManualVolError, add_manual_vol, manual_vols
from parallax.vol.pricing import black76
from parallax.vol.surface import FILTERS_DEFAULT, atm_vol, build_surface, constant_maturity_atm, filter_quotes, skew

SNAP = datetime(2026, 11, 27, 20, 0, tzinfo=UTC)
RATE = 0.04


def chain(F=90.0, vol=lambda k: 0.15 + 0.0 * k, expiries=(14, 45, 120), spread=0.02, bad=True):
    rows = []
    for d in expiries:
        exp = (SNAP + timedelta(days=d)).date()
        exp_dt = datetime(exp.year, exp.month, exp.day, 16, tzinfo=ET).astimezone(UTC)   # 4pm New York, DST-aware
        T = (exp_dt - SNAP).total_seconds() / (365 * 86400)
        df = math.exp(-RATE * T)
        for K in np.arange(70.0, 111.0, 2.0):
            k = math.log(K / F)
            for right, kind in (("C", "call"), ("P", "put")):
                mid = float(black76(F, K, vol(k), T, df, kind))
                rows.append({"ticker": "TLT", "expiry": exp, "right": right, "contract": f"{exp}{right}{K}",
                             "strike": K, "bid": max(mid - spread / 2, 0.0), "ask": mid + spread / 2, "mid": mid,
                             "last": mid, "volume": 10.0, "open_interest": 100.0, "yahoo_iv": 0.0,
                             "last_trade": SNAP, "underlying": F * math.exp(-RATE * T * 0), "known_time": SNAP})
    df = pl.DataFrame(rows)
    if bad:
        extra = df.head(4).with_columns(
            pl.Series("bid", [0.0, 5.0, 1.0, 1.0]), pl.Series("ask", [0.5, 4.0, 9.0, 1.1]),
            pl.Series("contract", ["zero_bid", "crossed", "wide", "short_dated"]),
            pl.Series("expiry", [df["expiry"][0]] * 3 + [(SNAP + timedelta(days=2)).date()]))
        df = pl.concat([df, extra.with_columns(((pl.col("bid") + pl.col("ask")) / 2).alias("mid"))])
    return df


def test_filters_drop_bad_quotes_and_itm():
    kept = filter_quotes(chain(), SNAP, forward={e: 90.0 for e in chain()["expiry"].unique()},
                         params=FILTERS_DEFAULT)
    assert not set(kept["contract"]) & {"zero_bid", "crossed", "wide", "short_dated"}
    itm = kept.filter(((pl.col("right") == "C") & (pl.col("strike") < 90)) |
                      ((pl.col("right") == "P") & (pl.col("strike") >= 90)))
    assert itm.height == 0


def test_forward_recovered_and_flat_vol_recovered():
    s = build_surface(chain(bad=False, spread=0.0), SNAP, rate=lambda t: RATE)
    for e, F in s.forwards.items():
        assert pytest.approx(90.0, abs=1e-6) == F, e
    assert s.quotes["iv"].drop_nans().to_numpy() == pytest.approx(0.15, abs=1e-6)
    for e in s.forwards:
        assert atm_vol(s, e) == pytest.approx(0.15, abs=1e-6)


def test_skewed_smile_atm_and_skew():
    s = build_surface(chain(vol=lambda k: 0.15 - 0.1 * k, bad=False, spread=0.0), SNAP, rate=lambda t: RATE)
    e = sorted(s.forwards)[1]
    assert atm_vol(s, e) == pytest.approx(0.15, abs=2e-3)
    assert skew(s, e, 0.10) == pytest.approx(0.02, abs=2e-3)


def test_constant_maturity_interpolates_total_variance():
    s = build_surface(chain(vol=lambda k: 0.15, bad=False, spread=0.0), SNAP, rate=lambda t: RATE)
    assert constant_maturity_atm(s, 30) == pytest.approx(0.15, abs=1e-6)
    assert math.isnan(constant_maturity_atm(s, 3))                     # not bracketed


# ---------------------------------------------------------------- manual vols
def test_manual_vol_is_point_in_time_and_needs_a_source(tmp_path):
    st = SeriesStore(tmp_path)
    now = datetime(2026, 11, 29, 15, tzinfo=UTC)
    with pytest.raises(ManualVolError):
        add_manual_vol(st, "swaption 1y10y", 95.0, date(2026, 11, 27), source="  ", now=now)
    with pytest.raises(ManualVolError):
        add_manual_vol(st, "swaption 1y10y", 95.0, date(2026, 12, 1), source="news", now=now)   # future obs
    add_manual_vol(st, "swaption 1y10y", 95.0, date(2026, 11, 27), source="public article X", now=now)
    h = st.history("manual_vols")
    assert h["known_time"][0] == now                                    # known when ENTERED, not obs date
    assert h["source"][0] == "public article X"
    assert manual_vols(st, now - timedelta(seconds=1)).height == 0
    assert manual_vols(st, now).height == 1
