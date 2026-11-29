"""Implied vs realized: each snapshot row uses only data known at the snapshot (ex-post column aside)."""
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml
from equity_helpers import business_days, price_rows
from test_vol_surface import SNAP, chain

from parallax.data import known_time as kt
from parallax.data.series_store import SeriesStore
from parallax.vol.compare import vol_compare

CFG = yaml.safe_load((Path(__file__).parents[1] / "config" / "signals.yaml").read_text())["vol"]
NOW = datetime(2027, 3, 1, tzinfo=UTC)


def _store(root, bump_after=None):
    s = SeriesStore(root)
    days = business_days(500, start=(SNAP - timedelta(days=500)).date())
    rng = np.random.default_rng(0)
    P = 90 * np.exp(np.cumsum(rng.standard_normal((len(days), 1)) * 0.01, axis=0))
    if bump_after:
        P[[i for i, d in enumerate(days) if d > bump_after]] *= np.exp(np.cumsum(
            rng.standard_normal((sum(d > bump_after for d in days), 1)) * 0.05, axis=0))
    s.append("prices_yf", price_rows(P, ["TLT"], days), source="t", retrieved_at=NOW)
    curve = [(f"UST_PAR_{lab}", d, 4.0, kt.treasury_par(d)) for d in days if d <= SNAP.date()
             for lab in ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]]
    s.append("treasury_par", pl.DataFrame(curve, schema=["series", "obs_date", "value", "known_time"], orient="row"),
             source="t", retrieved_at=NOW)
    d = root / "options" / "TLT"
    d.mkdir(parents=True, exist_ok=True)
    c = chain(bad=False, spread=0.0)
    c.write_parquet(d / "a.parquet")
    c.with_columns(pl.lit(SNAP + timedelta(hours=1)).cast(pl.Datetime("us", "UTC")).alias("known_time")) \
        .write_parquet(d / "b.parquet")
    return s


def test_flat_chain_gives_its_vol_and_rows_per_snapshot(tmp_path):
    t = vol_compare(_store(tmp_path), tmp_path, "TLT", CFG, now=NOW)
    assert t.height == 2
    assert t["iv30"][0] == pytest.approx(0.15, abs=1e-4)
    assert 0.05 < t["rv20"][0] < 0.4 and np.isfinite(t["iv_yield_bp_approx"][0])


def test_snapshot_rows_ignore_later_prices_except_the_expost_column(tmp_path):
    a = vol_compare(_store(tmp_path / "a"), tmp_path / "a", "TLT", CFG, now=NOW)
    b = vol_compare(_store(tmp_path / "b", bump_after=SNAP.date()), tmp_path / "b", "TLT", CFG, now=NOW)
    cols = [c for c in a.columns if not c.startswith("EXPOST")]
    assert a.select(cols).equals(b.select(cols))
    assert a["EXPOST_rv_next21"][0] != pytest.approx(b["EXPOST_rv_next21"][0])
