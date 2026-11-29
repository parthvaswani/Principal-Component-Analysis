"""XBRL fundamentals -> trailing metrics -> peer-relative valuation. Pure functions, no I/O.

Input facts are rows from the PIT `xbrl` dataset as known at the as-of time:
    series = 'TICKER|taxonomy:Concept|unit|period_start'   (start empty for instants)
    obs_date = period end, value

Normalisation:
- Concepts fall back in priority order PER PERIOD (companies switch tags over time).
- Quarters: explicit ~3-month facts, otherwise differences of year-to-date facts sharing a
  fiscal-year start (cash-flow statements are YTD only; Q4 = annual - 9M).
- TTM = last four CONTIGUOUS quarters; a gap means no TTM (never guessed).

Valuation: robust (Huber IRLS) regression of log(EV/Sales) on [1, revenue growth, FCF margin]
across the basket, so one extreme name can't distort every other name's peer-implied value. Each
name's premium measured leave-one-out (the name is not used to fit its own peer-implied value).
Descriptive only: ~13 names, trailing numbers, no estimates.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import polars as pl

REVENUE = ["us-gaap:Revenues", "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
           "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax", "us-gaap:SalesRevenueNet"]
CFO = ["us-gaap:NetCashProvidedByUsedInOperatingActivities",
       "us-gaap:NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]
CAPEX = ["us-gaap:PaymentsToAcquirePropertyPlantAndEquipment", "us-gaap:PaymentsToAcquireProductiveAssets"]
OP_INCOME = ["us-gaap:OperatingIncomeLoss"]
SHARES = ["dei:EntityCommonStockSharesOutstanding", "us-gaap:CommonStockSharesOutstanding"]
CASH = ["us-gaap:CashCashEquivalentsAndShortTermInvestments", "us-gaap:CashAndCashEquivalentsAtCarryingValue"]
ST_INV = ["us-gaap:ShortTermInvestments", "us-gaap:AvailableForSaleSecuritiesDebtSecuritiesCurrent",
          "us-gaap:MarketableSecuritiesCurrent"]
DEBT = ["us-gaap:LongTermDebt", "us-gaap:ConvertibleNotesPayable", "us-gaap:LongTermDebtNoncurrent",
        "us-gaap:ConvertibleDebtNoncurrent", "us-gaap:SeniorNotes"]


class InsufficientPeers(ValueError):
    pass


def _parse(facts: pl.DataFrame, ticker: str) -> pl.DataFrame:
    f = facts.filter(pl.col("series").str.starts_with(f"{ticker}|"))
    parts = pl.col("series").str.split("|")
    return f.with_columns(parts.list.get(1).alias("concept"), parts.list.get(2).alias("unit"),
                          parts.list.get(3).alias("start_s")).with_columns(
        pl.when(pl.col("start_s") == "").then(None).otherwise(pl.col("start_s")).str.to_date().alias("start"))


def _durations(facts: pl.DataFrame, ticker: str, concepts: list[str]) -> pl.DataFrame:
    """Latest value per (start, end), choosing the highest-priority concept present for that period."""
    f = _parse(facts, ticker).filter(pl.col("concept").is_in(concepts) & pl.col("start").is_not_null())
    if f.is_empty():
        return pl.DataFrame(schema={"start": pl.Date, "end": pl.Date, "value": pl.Float64})
    prio = {c: i for i, c in enumerate(concepts)}
    f = f.with_columns(pl.col("concept").replace_strict(prio, return_dtype=pl.Int64).alias("prio"))
    f = f.sort(["start", "obs_date", "prio", "known_time"]).group_by(["start", "obs_date"], maintain_order=True)\
        .agg(pl.col("prio").first().alias("p"), pl.col("value").filter(pl.col("prio") == pl.col("prio").min()).last())
    return f.select(pl.col("start"), pl.col("obs_date").alias("end"), pl.col("value")).sort(["start", "end"])


def _days(s: date, e: date) -> int:
    return (e - s).days + 1


def quarters(facts: pl.DataFrame, ticker: str, concepts: list[str]) -> pl.DataFrame:
    d = _durations(facts, ticker, concepts)
    q: dict[tuple[date, date], float] = {}
    for r in d.iter_rows(named=True):                       # explicit quarters
        if 80 <= _days(r["start"], r["end"]) <= 100:
            q[(r["start"], r["end"])] = r["value"]
    for _, grp in d.group_by("start", maintain_order=True):   # YTD differences within a fiscal year
        g = grp.sort("end").to_dicts()
        ytd = [r for r in g if _days(r["start"], r["end"]) >= 80]
        for prev, cur in zip(ytd, ytd[1:], strict=False):
            qs = prev["end"] + timedelta(days=1)
            if 80 <= _days(qs, cur["end"]) <= 100 and (qs, cur["end"]) not in q:
                q[(qs, cur["end"])] = cur["value"] - prev["value"]
    # annual minus the three explicit quarters inside it (Q4 when Q1-Q3 are explicit but YTD isn't)
    for r in d.iter_rows(named=True):
        if 350 <= _days(r["start"], r["end"]) <= 380:
            inside = [(k, v) for k, v in q.items() if k[0] >= r["start"] and k[1] <= r["end"]]
            ends = {k[1] for k, _ in inside}
            if len(inside) == 3 and r["end"] not in ends:
                last_end = max(ends)
                q[(last_end + timedelta(days=1), r["end"])] = r["value"] - sum(v for _, v in inside)
    rows = sorted((s, e, v) for (s, e), v in q.items())
    return pl.DataFrame(rows, schema={"start": pl.Date, "end": pl.Date, "value": pl.Float64}, orient="row")


def ttm(q: pl.DataFrame, end: date | None = None) -> tuple[float, date] | None:
    """Sum of the 4 contiguous quarters ending at `end` (default: latest quarter)."""
    if q.is_empty():
        return None
    q = q.sort("end")
    if end is None:
        end = q["end"].max()
    rows = q.filter(pl.col("end") <= end).tail(4).to_dicts()
    if len(rows) < 4 or rows[-1]["end"] != end:
        return None
    for a, b in zip(rows, rows[1:], strict=False):
        if abs((b["start"] - a["end"]).days - 1) > 5:
            return None
    return float(sum(r["value"] for r in rows)), end


def latest_instant(facts: pl.DataFrame, ticker: str, concepts: list[str],
                   on_or_before: date) -> tuple[float, date] | None:
    f = _parse(facts, ticker).filter(pl.col("concept").is_in(concepts) & pl.col("start").is_null()
                                     & (pl.col("obs_date") <= on_or_before))
    if f.is_empty():
        return None
    prio = {c: i for i, c in enumerate(concepts)}
    f = f.with_columns(pl.col("concept").replace_strict(prio, return_dtype=pl.Int64).alias("prio"))
    r = f.sort(["obs_date", "prio", "known_time"], descending=[True, False, True]).row(0, named=True)
    return float(r["value"]), r["obs_date"]


def company_metrics(facts: pl.DataFrame, ticker: str, price: float, as_of: date,
                    splits: list[tuple[date, float]]) -> dict:
    """Trailing metrics from facts KNOWN at as_of. `price` is the raw (unadjusted) close at as_of."""
    out: dict = {"ticker": ticker}
    rev_q = quarters(facts, ticker, REVENUE)
    rev = ttm(rev_q)
    sh = latest_instant(facts, ticker, SHARES, as_of)
    missing = [n for n, v in (("revenue", rev), ("shares", sh)) if v is None]
    if missing:
        return {**out, "status": "missing " + ", ".join(missing)}
    rev_v, rev_end = rev
    prev = ttm(rev_q, end=_year_before(rev_q, rev_end))
    cfo, capex = ttm(quarters(facts, ticker, CFO)), ttm(quarters(facts, ticker, CAPEX))
    op = ttm(quarters(facts, ticker, OP_INCOME))
    shares, sh_date = sh
    shares *= float(np.prod([r for d, r in splits if sh_date < d <= as_of])) if splits else 1.0
    cash = latest_instant(facts, ticker, CASH, as_of)
    st = latest_instant(facts, ticker, ST_INV, as_of)
    debt = latest_instant(facts, ticker, DEBT, as_of)
    combined = cash is not None and "ShortTermInvestments" in _concept_of(facts, ticker, CASH, cash[1])
    cash_v = (cash[0] if cash else 0.0) + (st[0] if st and cash and st[1] == cash[1] and not combined else 0.0)
    debt_v = debt[0] if debt else 0.0
    mcap = shares * price
    ev = mcap + debt_v - cash_v
    notes = [n for n, ok in (("no debt tag: assumed 0", debt is not None), ("no cash tag: assumed 0", cash is not None),
                             ("no FCF", cfo is not None and capex is not None)) if not ok]
    return {**out, "status": "ok", "ttm_end": rev_end, "ttm_revenue": rev_v,
            "revenue_growth": (rev_v / prev[0] - 1) if prev and prev[0] > 0 else None,
            "fcf_margin": ((cfo[0] - capex[0]) / rev_v) if cfo and capex and rev_v else None,
            "op_margin": (op[0] / rev_v) if op and rev_v else None,
            "shares": shares, "market_cap": mcap, "cash": cash_v, "debt": debt_v, "ev": ev,
            "ev_sales": ev / rev_v if rev_v else None, "notes": "; ".join(notes)}


def _concept_of(facts: pl.DataFrame, ticker: str, concepts: list[str], on: date) -> str:
    f = _parse(facts, ticker).filter(pl.col("concept").is_in(concepts) & (pl.col("obs_date") == on)
                                     & pl.col("start").is_null())
    prio = {c: i for i, c in enumerate(concepts)}
    return min(f["concept"].to_list(), key=lambda c: prio[c]) if f.height else ""


def _year_before(q: pl.DataFrame, end: date) -> date | None:
    target = end - timedelta(days=365)
    c = q.filter((pl.col("end") - pl.lit(target)).dt.total_days().abs() <= 10)
    return c["end"].max() if c.height else None


def huber_fit(X: np.ndarray, y: np.ndarray, c: float = 1.345, iters: int = 50) -> np.ndarray:
    """Huber M-estimator via IRLS (deterministic). Scale = MAD of residuals."""
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    for _ in range(iters):
        r = y - X @ b
        scale = 1.4826 * np.median(np.abs(r - np.median(r)))
        if scale < 1e-12:
            break
        u = np.abs(r) / (c * scale)
        w = np.where(u <= 1, 1.0, 1.0 / u)
        sw = np.sqrt(w)
        b_new, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        if np.allclose(b_new, b, atol=1e-12):
            b = b_new
            break
        b = b_new
    return b


def valuation_table(metrics: list[dict], min_peers: int = 6) -> pl.DataFrame:
    usable = [m for m in metrics if m.get("status") == "ok" and m.get("revenue_growth") is not None
              and m.get("fcf_margin") is not None and m.get("ev_sales") and m["ev_sales"] > 0]
    if len(usable) < min_peers:
        raise InsufficientPeers(f"{len(usable)} usable peers; need {min_peers} for a peer regression")
    y = np.log([m["ev_sales"] for m in usable])
    X = np.column_stack([np.ones(len(usable)), [m["revenue_growth"] for m in usable],
                         [m["fcf_margin"] for m in usable]])
    beta = huber_fit(X, y)
    prem = {}
    for i, m in enumerate(usable):
        keep = np.arange(len(usable)) != i
        b_i = huber_fit(X[keep], y[keep])
        prem[m["ticker"]] = (float(np.exp(y[i] - X[i] @ beta) - 1), float(np.exp(y[i] - X[i] @ b_i) - 1))
    rows = []
    for m in metrics:
        p = prem.get(m["ticker"])
        status = m.get("status", "?")
        if status == "ok" and p is None:
            status = "ok (excluded: missing growth or FCF)"
        label = None
        if p is not None:
            label = ("rich vs peer-implied" if p[1] > 0.25 else "cheap vs peer-implied" if p[1] < -0.25
                     else "in line with peers")
        rows.append({"ticker": m["ticker"], "status": status, "ev_sales": m.get("ev_sales"),
                     "revenue_growth": m.get("revenue_growth"), "fcf_margin": m.get("fcf_margin"),
                     "op_margin": m.get("op_margin"), "premium": p[0] if p else None,
                     "loo_premium": p[1] if p else None, "label": label, "notes": m.get("notes", "")})
    return pl.DataFrame(rows, schema={"ticker": pl.Utf8, "status": pl.Utf8, "ev_sales": pl.Float64,
                                      "revenue_growth": pl.Float64, "fcf_margin": pl.Float64,
                                      "op_margin": pl.Float64, "premium": pl.Float64, "loo_premium": pl.Float64,
                                      "label": pl.Utf8, "notes": pl.Utf8})
