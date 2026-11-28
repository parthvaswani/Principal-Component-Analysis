"""Business-day calendars. Equities follow NYSE; Fed/FRED releases follow US federal holidays.

They differ (e.g. Columbus Day: NYSE open, Fed closed; Good Friday: NYSE closed, Fed open).
"""
from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")


@lru_cache(maxsize=1)
def _nyse():
    import exchange_calendars as xcals
    return xcals.get_calendar("XNYS", start="1990-01-01")


@lru_cache(maxsize=64)
def _fed_holidays(year: int) -> frozenset[date]:
    from pandas.tseries.holiday import USFederalHolidayCalendar
    hol = USFederalHolidayCalendar().holidays(start=f"{year}-01-01", end=f"{year}-12-31")
    return frozenset(d.date() for d in hol)


def is_nyse_session(d: date) -> bool:
    return bool(_nyse().is_session(d.isoformat()))


def nyse_sessions(start: date, end: date) -> list[date]:
    return [ts.date() for ts in _nyse().sessions_in_range(start.isoformat(), end.isoformat())]


def is_fed_business_day(d: date) -> bool:
    return d.weekday() < 5 and d not in _fed_holidays(d.year)


def next_fed_business_day(d: date) -> date:
    n = d + timedelta(days=1)
    while not is_fed_business_day(n):
        n += timedelta(days=1)
    return n
