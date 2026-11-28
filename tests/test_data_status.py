from datetime import UTC, date, datetime

import polars as pl

from parallax.data.catalog import CATALOG
from parallax.data.series_store import SeriesStore
from parallax.data.status import data_status

T = datetime(2024, 12, 2, 23, tzinfo=UTC)


def test_every_dataset_has_caveats():
    for name, meta in CATALOG.items():
        assert meta["caveats"], name
        assert meta["source"], name


def test_status_reports_freshness_and_caveats(tmp_path):
    s = SeriesStore(tmp_path)
    s.append("treasury_par", pl.DataFrame({"series": ["UST_PAR_10Y", "UST_PAR_2Y"],
                                           "obs_date": [date(2024, 12, 2)] * 2, "value": [4.2, 4.1],
                                           "known_time": [T, T]}), source="treasury", retrieved_at=T)
    (row,) = [r for r in data_status(tmp_path) if r["dataset"] == "treasury_par"]
    assert row["rows"] == 2 and row["series"] == 2
    assert row["last_obs"] == date(2024, 12, 2) and row["last_known"] == T
    assert any("smoothed" in c.lower() for c in row["caveats"])


def test_status_lists_catalog_datasets_even_when_empty(tmp_path):
    names = {r["dataset"] for r in data_status(tmp_path)}
    assert set(CATALOG) <= names
