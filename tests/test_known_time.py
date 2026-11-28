from datetime import UTC, date, datetime

import pytest

from parallax.data import known_time as kt
from parallax.data.calendar import ET, is_nyse_session, next_fed_business_day


def _et(y, m, d, hh, mm=0):
    return datetime(y, m, d, hh, mm, tzinfo=ET).astimezone(UTC)


def test_all_known_times_are_utc_aware():
    for v in (kt.treasury_par(date(2024, 12, 2)), kt.fred_h15(date(2024, 12, 2)),
              kt.equity_close(date(2024, 12, 2)), kt.corporate_action(date(2024, 12, 2)),
              kt.edgar_acceptance("2024-11-01T16:06:23.000Z"), kt.edgar_filed_fallback(date(2024, 11, 1))):
        assert v.tzinfo is not None and v.utcoffset().total_seconds() == 0


def test_treasury_same_day_6pm_et_across_dst():
    assert kt.treasury_par(date(2024, 7, 1)) == _et(2024, 7, 1, 18)          # EDT
    assert kt.treasury_par(date(2024, 12, 2)) == _et(2024, 12, 2, 18)        # EST
    assert kt.treasury_par(date(2024, 7, 1)).hour == 22 and kt.treasury_par(date(2024, 12, 2)).hour == 23


@pytest.mark.parametrize("obs, known", [
    (date(2024, 11, 27), date(2024, 11, 29)),    # Wed -> Thanksgiving skipped -> Fri
    (date(2024, 11, 29), date(2024, 12, 2)),     # Fri -> Mon
    (date(2024, 12, 24), date(2024, 12, 26)),    # Christmas skipped
    (date(2024, 10, 11), date(2024, 10, 15)),    # Columbus Day: Fed closed, NYSE open
])
def test_fred_h15_next_fed_business_day(obs, known):
    assert next_fed_business_day(obs) == known
    assert kt.fred_h15(obs) == _et(known.year, known.month, known.day, 16, 15)


def test_nyse_calendar_differs_from_fed():
    assert is_nyse_session(date(2024, 10, 14))           # Columbus Day: NYSE open
    assert not is_nyse_session(date(2024, 11, 28))       # Thanksgiving
    assert not is_nyse_session(date(2024, 3, 29))        # Good Friday


def test_equity_close_and_corporate_action():
    assert kt.equity_close(date(2024, 6, 10)) == _et(2024, 6, 10, 17)
    assert kt.corporate_action(date(2024, 6, 10)) == _et(2024, 6, 10, 9, 30)


def test_edgar_acceptance_read_as_eastern_even_with_z_suffix():
    # EDGAR's submissions JSON labels acceptance times with 'Z', but the clock is Eastern.
    # Reading it as ET gives the LATER (conservative) instant, so it can never cause look-ahead.
    got = kt.edgar_acceptance("2024-11-01T16:06:23.000Z")
    assert got == _et(2024, 11, 1, 16, 6).replace(second=23)
    assert got > datetime(2024, 11, 1, 16, 6, 23, tzinfo=UTC)


def test_edgar_filed_fallback_is_end_of_day_et():
    assert kt.edgar_filed_fallback(date(2024, 11, 1)) == _et(2024, 11, 1, 23, 59).replace(second=59)
