"""When could we first have known each observation? All rules return tz-aware UTC datetimes.

Rules are deliberately conservative (later rather than earlier): a too-late known_time only
delays a signal by a day; a too-early one is look-ahead bias.
"""
from __future__ import annotations

from datetime import UTC, date, datetime, time

from .calendar import ET, next_fed_business_day


def _et(d: date, t: time) -> datetime:
    return datetime.combine(d, t, tzinfo=ET).astimezone(UTC)


def treasury_par(obs: date) -> datetime:
    """Treasury par curve: based on ~3:30pm ET marks, posted end of day. Use 18:00 ET same day."""
    return _et(obs, time(18, 0))


def fred_h15(obs: date) -> datetime:
    """FRED DGS* series come from the Fed's H.15, published the next federal business day ~16:15 ET."""
    return _et(next_fed_business_day(obs), time(16, 15))


def equity_close(obs: date) -> datetime:
    """Daily bar: known after the close; 17:00 ET leaves room for the closing auction prints."""
    return _et(obs, time(17, 0))


def corporate_action(ex_date: date) -> datetime:
    """Splits/dividends: certainly known by the ex-date open (usually announced weeks before)."""
    return _et(ex_date, time(9, 30))


def edgar_acceptance(s: str) -> datetime:
    """EDGAR acceptanceDateTime. The JSON carries a 'Z' suffix but the clock is Eastern time.

    Reading it as ET yields the later of the two interpretations, so it is safe either way.
    """
    naive = datetime.fromisoformat(s.replace("Z", "").split(".")[0])
    return naive.replace(tzinfo=ET).astimezone(UTC)


def edgar_filed_fallback(filed: date) -> datetime:
    """No acceptance time available: assume end of the filing day, Eastern."""
    return _et(filed, time(23, 59, 59))
