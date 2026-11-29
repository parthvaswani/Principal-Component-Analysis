from datetime import date

import numpy as np
import polars as pl
import pytest

from parallax.fixed_income.butterfly import (
    FITicket,
    fly_history,
    fly_level_bp,
    pca_weights,
    rolldown_bp,
    tenor_dv01,
    weights_5050,
)
from parallax.fixed_income.synthetic import TENORS_YEARS, make_curve

LABELS = ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]


def _wide(T=700, seed=0):
    y = make_curve(T=T, seed=seed)
    days = [date(2015, 1, 1) + np.timedelta64(i, "D").astype(object) for i in range(T)]
    return pl.DataFrame({"obs_date": days, **{f"UST_PAR_{lab}": y[:, j] for j, lab in enumerate(LABELS)}})


def test_fly_level():
    assert fly_level_bp(0.040, 0.042, 0.043) == pytest.approx(10.0)


def test_5050_is_dv01_neutral():
    w = weights_5050()
    assert w["body"] == 1.0 and w["short"] == w["long"] == pytest.approx(-0.5)
    assert w["short"] + w["body"] + w["long"] == pytest.approx(0.0)


def test_pca_weights_neutral_to_level_and_slope():
    rng = np.random.default_rng(0)
    L = np.linalg.qr(rng.standard_normal((3, 3)))[0][:, :2]           # (3 legs, 2 PCs)
    w = pca_weights(L)
    x = np.array([w["short"], w["body"], w["long"]])
    assert w["body"] == 1.0 and abs(x @ L[:, 0]) < 1e-12 and abs(x @ L[:, 1]) < 1e-12


def test_tenor_dv01_par_bond():
    d = tenor_dv01(10.0, 0.04)                                        # $ per bp per $1mm face
    assert 780 < d < 830


def test_rolldown_zero_on_flat_curve_and_positive_on_upward_slope():
    flat = dict(zip(TENORS_YEARS, np.full(len(TENORS_YEARS), 4.0), strict=True))
    up = dict(zip(TENORS_YEARS, 3.0 + 0.1 * TENORS_YEARS, strict=True))
    assert rolldown_bp(flat, 10.0, 0.25) == pytest.approx(0.0)
    assert rolldown_bp(up, 10.0, 0.25) > 0


def test_fly_history_point_in_time():
    w = _wide()
    base = fly_history(w, ("2Y", "5Y", "10Y"), z_window=250, pca_window=250)
    w2 = w.with_columns(pl.when(pl.int_range(pl.len()) >= 600).then(pl.col("UST_PAR_5Y") + 1.0)
                        .otherwise(pl.col("UST_PAR_5Y")).alias("UST_PAR_5Y"))
    again = fly_history(w2, ("2Y", "5Y", "10Y"), z_window=250, pca_window=250)
    assert base.head(600).equals(again.head(600))
    assert {"fly_bp", "z", "w_short_pca", "w_long_pca"} <= set(base.columns)


def test_fi_ticket_is_research_only_and_never_executable():
    t = FITicket(name="2s5s10s", legs=[("2Y", -0.5), ("5Y", 1.0), ("10Y", -0.5)], dv01_target=10.0,
                 rationale="z=+2.1", as_of=date(2024, 12, 31))
    assert t.research_only and not t.executable
    assert t.micro_yield_futures_lots() == {"2Y": -0.5, "5Y": 1.0, "10Y": -0.5}
    with pytest.raises(ValueError):
        FITicket(name="x", legs=[("2Y", 1.0)], dv01_target=10.0, rationale="", as_of=date(2024, 1, 1),
                 research_only=False)


def test_flat_unmoving_curve_gives_no_pca_weights_instead_of_crashing():
    days = [date(2020, 1, 1) + np.timedelta64(i, "D").astype(object) for i in range(300)]
    w = pl.DataFrame({"obs_date": days, **{f"UST_PAR_{lab}": [4.0] * 300 for lab in LABELS}})
    h = fly_history(w, ("2Y", "5Y", "10Y"), z_window=60, pca_window=60)
    assert h["w_short_pca"].null_count() == 300 and (h["fly_bp"] == 0).all()
