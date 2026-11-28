from datetime import UTC, date, datetime, timedelta

import polars as pl
import pytest

from parallax.data.series_store import SeriesStore, stamp_known_time

T0 = datetime(2024, 12, 1, tzinfo=UTC)


def _rows(items):
    return pl.DataFrame(items, schema={"series": pl.Utf8, "obs_date": pl.Date, "value": pl.Float64,
                                       "known_time": pl.Datetime("us", "UTC")}, orient="row")


@pytest.fixture
def store(tmp_path):
    return SeriesStore(tmp_path)


def test_as_of_hides_rows_not_yet_known(store):
    store.append("x", _rows([("A", date(2024, 12, 1), 1.0, T0), ("A", date(2024, 12, 2), 2.0, T0 + timedelta(days=1))]),
                 source="t", retrieved_at=T0 + timedelta(days=5))
    assert store.as_of("x", T0).height == 1
    assert store.as_of("x", T0 + timedelta(days=1)).height == 2


def test_revision_is_new_vintage_and_old_value_kept(store):
    store.append("x", _rows([("A", date(2024, 12, 1), 1.0, T0)]), source="t", retrieved_at=T0)
    store.append("x", _rows([("A", date(2024, 12, 1), 1.5, T0 + timedelta(days=3))]), source="t",
                 retrieved_at=T0 + timedelta(days=3))
    h = store.history("x")
    assert h.height == 2 and sorted(h["vintage"].to_list()) == [1, 2]
    assert store.as_of("x", T0 + timedelta(days=1))["value"].to_list() == [1.0]
    assert store.as_of("x", T0 + timedelta(days=4))["value"].to_list() == [1.5]


def test_identical_refetch_adds_nothing(store):
    r = _rows([("A", date(2024, 12, 1), 1.0, T0)])
    assert store.append("x", r, source="t", retrieved_at=T0) == 1
    assert store.append("x", r, source="t", retrieved_at=T0 + timedelta(days=9)) == 0
    assert store.history("x").height == 1


def test_append_never_rewrites_existing_rows(store):
    store.append("x", _rows([("A", date(2024, 12, 1), 1.0, T0)]), source="t", retrieved_at=T0)
    before = store.history("x")
    store.append("x", _rows([("A", date(2024, 12, 1), 9.0, T0 + timedelta(days=2)),
                             ("B", date(2024, 12, 1), 3.0, T0)]), source="t", retrieved_at=T0 + timedelta(days=2))
    after = store.history("x")
    assert after.head(before.height).equals(before)


def test_future_perturbation_does_not_change_past_as_of(store):
    """Point-in-time guarantee: anything learned later can't change what was knowable earlier."""
    base = [("A", date(2024, 12, d), float(d), T0 + timedelta(days=d)) for d in range(1, 11)]
    store.append("x", _rows(base), source="t", retrieved_at=T0 + timedelta(days=11))
    cut = T0 + timedelta(days=5, hours=1)
    before = store.as_of("x", cut)
    store.append("x", _rows([("A", date(2024, 12, 3), 999.0, T0 + timedelta(days=20)),      # revision
                             ("A", date(2024, 12, 20), 5.0, T0 + timedelta(days=20)),       # new obs
                             ("B", date(2024, 12, 2), 7.0, T0 + timedelta(days=30))]),      # new series
                 source="t", retrieved_at=T0 + timedelta(days=30))
    assert store.as_of("x", cut).equals(before)


def test_wide_pivot(store):
    store.append("x", _rows([("A", date(2024, 12, 1), 1.0, T0), ("B", date(2024, 12, 1), 2.0, T0)]),
                 source="t", retrieved_at=T0)
    w = store.wide("x", T0)
    assert w.columns == ["obs_date", "A", "B"] and w.row(0) == (date(2024, 12, 1), 1.0, 2.0)


def test_stamp_known_time_rule_for_new_keys_retrieval_time_for_revisions(store):
    rule = lambda d: datetime(d.year, d.month, d.day, 23, tzinfo=UTC)   # noqa: E731
    first = pl.DataFrame({"series": ["A"], "obs_date": [date(2024, 12, 1)], "value": [1.0]})
    r1 = T0 + timedelta(days=100)                                       # backfilled long after
    s1 = stamp_known_time(store, "x", first, rule, r1)
    assert s1["known_time"][0] == rule(date(2024, 12, 1))
    store.append("x", s1, source="t", retrieved_at=r1)
    revised = first.with_columns(pl.lit(1.2).alias("value"))
    r2 = r1 + timedelta(days=1)
    s2 = stamp_known_time(store, "x", revised, rule, r2)
    assert s2["known_time"][0] == r2                                    # we only learned it at r2
    same = stamp_known_time(store, "x", first, rule, r2)
    assert same["known_time"][0] == rule(date(2024, 12, 1))


def test_missing_dataset_is_empty(store):
    assert store.as_of("nope", T0).height == 0 and store.datasets() == []


def test_one_batch_with_original_and_restatement_keeps_both(store):
    """An XBRL download carries the original value and a later restatement of the same period."""
    rows = _rows([("A", date(2024, 7, 31), 7837.0, T0), ("A", date(2024, 7, 31), 7840.0, T0 + timedelta(days=90))])
    assert store.append("x", rows, source="t", retrieved_at=T0 + timedelta(days=100)) == 2
    assert store.as_of("x", T0 + timedelta(days=1))["value"].to_list() == [7837.0]
    assert store.as_of("x", T0 + timedelta(days=91))["value"].to_list() == [7840.0]
    assert store.append("x", rows, source="t", retrieved_at=T0 + timedelta(days=200)) == 0    # refetch: no-op
