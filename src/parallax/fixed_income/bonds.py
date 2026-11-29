"""US Treasury note/bond and bill maths. Deterministic, no data access.

Conventions (as in Treasury's auction pricing formula, 31 CFR 356 App. B):
- Semiannual coupons; schedule stepped back from maturity (end-of-month rule if maturity is a
  month-end). Act/Act (ICMA) accrual: accrued = c/2 * days(prev, settle) / days(prev, next).
- Price for yield y (default "treasury" convention, as in Treasury's auction formula):
  dirty = [sum_j CF_j / (1+y/2)^j] / (1 + w*y/2), j = whole periods after the next coupon,
  w = days(settle, next)/days(prev, next). "street" convention compounds the fractional
  period instead: dirty = sum_j CF_j / (1+y/2)^(j+w). Identical on coupon dates.
- Settlement T+1 on the federal business-day calendar.
Limitations: odd first coupons are not modelled (Treasury new issues are dated on-cycle).
"""
from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date

from scipy.optimize import brentq

from parallax.data.calendar import next_fed_business_day


@dataclass(frozen=True)
class Bond:
    coupon: float          # annual rate, decimal (0.045 = 4.5%)
    maturity: date
    dated: date            # original dated / issue date


def _eom(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, eom: bool | None = None) -> date:
    eom = _eom(d) if eom is None else eom
    m0 = d.month - 1 + months
    y, m = d.year + m0 // 12, m0 % 12 + 1
    last = calendar.monthrange(y, m)[1]
    return date(y, m, last if eom else min(d.day, last))


def settlement_date(trade: date) -> date:
    return next_fed_business_day(trade)


def _schedule(b: Bond, settle: date) -> tuple[date, date, int]:
    """(previous coupon date, next coupon date, number of coupons remaining after settle)."""
    if not b.dated <= settle < b.maturity:
        raise ValueError("settlement must be on/after the dated date and before maturity")
    eom = _eom(b.maturity)
    k, nxt = 0, b.maturity
    while True:
        prev = add_months(b.maturity, -6 * (k + 1), eom)
        if prev <= settle:
            return prev, nxt, k + 1
        k, nxt = k + 1, prev


def _parts(b: Bond, settle: date) -> tuple[float, float, int, float]:
    prev, nxt, n = _schedule(b, settle)
    E = (nxt - prev).days
    return (settle - prev).days / E, (nxt - settle).days / E, n, 100 * b.coupon / 2


def accrued(b: Bond, settle: date) -> float:
    a, _, _, cpn = _parts(b, settle)
    return cpn * a


Convention = str   # "treasury": simple interest over the fractional first period (31 CFR 356 App. B,
                   #  Bloomberg "Treasury convention"); "street": compound (Bloomberg "street").


def _g_terms(b: Bond, settle: date) -> tuple[list[tuple[int, float]], float]:
    """Cash flows indexed by whole periods j AFTER the next coupon date, and w."""
    _, w, n, cpn = _parts(b, settle)
    cfs = [(j, cpn) for j in range(n)]
    cfs[-1] = (n - 1, cpn + 100)
    return cfs, w


def _value_and_derivs(b: Bond, y: float, settle: date, convention: Convention) -> tuple[float, float, float]:
    """Dirty price P and its first and second derivatives in y."""
    cfs, w = _g_terms(b, settle)
    v = 1 / (1 + y / 2)
    if convention == "street":
        ts = [(j + w, cf) for j, cf in cfs]
        p = sum(cf * v ** t for t, cf in ts)
        d1 = -sum(cf * t * v ** (t + 1) for t, cf in ts) / 2
        d2 = sum(cf * t * (t + 1) * v ** (t + 2) for t, cf in ts) / 4
        return p, d1, d2
    if convention != "treasury":
        raise ValueError("convention must be 'treasury' or 'street'")
    g = sum(cf * v ** j for j, cf in cfs)
    g1 = -sum(cf * j * v ** (j + 1) for j, cf in cfs) / 2
    g2 = sum(cf * j * (j + 1) * v ** (j + 2) for j, cf in cfs) / 4
    h = 1 / (1 + w * y / 2)
    h1, h2 = -(w / 2) * h * h, 2 * (w / 2) ** 2 * h ** 3
    return g * h, g1 * h + g * h1, g2 * h + 2 * g1 * h1 + g * h2


def dirty_from_yield(b: Bond, y: float, settle: date, convention: Convention = "treasury") -> float:
    return _value_and_derivs(b, y, settle, convention)[0]


def price_from_yield(b: Bond, y: float, settle: date, convention: Convention = "treasury") -> float:
    """Clean price per 100 face."""
    return dirty_from_yield(b, y, settle, convention) - accrued(b, settle)


def yield_from_price(b: Bond, clean: float, settle: date, convention: Convention = "treasury") -> float:
    return float(brentq(lambda y: price_from_yield(b, y, settle, convention) - clean, -0.5, 1.0,
                        xtol=1e-14, maxiter=200))


def modified_duration(b: Bond, y: float, settle: date, convention: Convention = "treasury") -> float:
    p, d1, _ = _value_and_derivs(b, y, settle, convention)
    return -d1 / p


def macaulay_duration(b: Bond, y: float, settle: date, convention: Convention = "treasury") -> float:
    return modified_duration(b, y, settle, convention) * (1 + y / 2)


def dv01(b: Bond, y: float, settle: date, convention: Convention = "treasury") -> float:
    """Dollar value of 1bp per 100 face (dirty-price sensitivity)."""
    p, d1, _ = _value_and_derivs(b, y, settle, convention)
    return -d1 / 1e4


def convexity(b: Bond, y: float, settle: date, convention: Convention = "treasury") -> float:
    p, _, d2 = _value_and_derivs(b, y, settle, convention)
    return d2 / p


def bill_price_from_discount(discount: float, days: int) -> float:
    return 100 * (1 - discount * days / 360)


def bill_bey(price: float, days: int, year_days: int = 365) -> float:
    """Bond-equivalent yield for bills with <= half a year to maturity."""
    return (100 - price) / price * year_days / days
