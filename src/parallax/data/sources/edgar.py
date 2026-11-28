"""SEC EDGAR: company tickers, filing index (submissions), XBRL company facts.

SEC requires a User-Agent with your name and contact email. Set SEC_USER_AGENT in your own
shell; Parallax never stores or invents it. Requests are spaced to stay under 10/s.

Point-in-time: each XBRL fact is stamped with the acceptance time of the filing (accession)
that reported it. A value restated in a later filing becomes a new vintage at that later time.
"""
from __future__ import annotations

import json
import os
from datetime import UTC, date, datetime

import polars as pl

from .. import known_time as kt
from ..raw_cache import RawCache
from ..series_store import SeriesStore

DATASET = "xbrl"
FILINGS = "edgar_filings"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"


class MissingUserAgent(RuntimeError):
    pass


def user_agent() -> str:
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if not ua or "@" not in ua:
        raise MissingUserAgent("set SEC_USER_AGENT='Your Name you@example.com' in your shell (SEC requires it)")
    return ua


def cik10(cik: int) -> str:
    return f"{cik:010d}"


def submissions_url(cik: int) -> str:
    return f"https://data.sec.gov/submissions/CIK{cik10(cik)}.json"


def facts_url(cik: int) -> str:
    return f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10(cik)}.json"


def parse_company_tickers(j: dict) -> dict[str, int]:
    return {v["ticker"].upper(): int(v["cik_str"]) for v in j.values()}


def parse_submissions(j: dict, ticker: str) -> pl.DataFrame:
    r = j["filings"]["recent"]
    n = len(r["accessionNumber"])

    def _d(s):
        return date.fromisoformat(s) if s else None

    return pl.DataFrame({
        "ticker": [ticker] * n,
        "cik": [int(j["cik"])] * n,
        "accession": r["accessionNumber"],
        "form": r["form"],
        "filing_date": [_d(s) for s in r["filingDate"]],
        "report_date": [_d(s) for s in r.get("reportDate", [""] * n)],
        "known_time": [kt.edgar_acceptance(s) for s in r["acceptanceDateTime"]],
        "primary_doc": r.get("primaryDocument", [""] * n),
    }, schema_overrides={"known_time": pl.Datetime("us", "UTC"), "filing_date": pl.Date, "report_date": pl.Date})


def accession_known_times(filings: pl.DataFrame) -> dict[str, datetime]:
    return dict(zip(filings["accession"].to_list(), filings["known_time"].to_list(), strict=True))


def parse_companyfacts(j: dict, ticker: str, accn_known: dict[str, datetime]) -> pl.DataFrame:
    """Long rows; series = 'TICKER|taxonomy:Concept|unit|period_start' (start empty for instants)."""
    out = []
    for tax, concepts in j.get("facts", {}).items():
        for concept, body in concepts.items():
            for unit, facts in body.get("units", {}).items():
                for f in facts:
                    kt_ = accn_known.get(f.get("accn", ""))
                    if kt_ is None:
                        kt_ = kt.edgar_filed_fallback(date.fromisoformat(f["filed"]))
                    out.append((f"{ticker}|{tax}:{concept}|{unit}|{f.get('start', '')}",
                                date.fromisoformat(f["end"]), float(f["val"]), kt_))
    return pl.DataFrame(out, schema={"series": pl.Utf8, "obs_date": pl.Date, "value": pl.Float64,
                                     "known_time": pl.Datetime("us", "UTC")}, orient="row")


def _append_filings(root, filings: pl.DataFrame) -> int:
    from pathlib import Path
    p = Path(root) / "pit" / f"{FILINGS}.parquet"
    old = pl.read_parquet(p) if p.exists() else filings.clear()
    new = filings.join(old.select("accession"), on="accession", how="anti")
    if new.is_empty():
        return 0
    p.parent.mkdir(parents=True, exist_ok=True)
    pl.concat([old, new]).write_parquet(p)
    return new.height


def read_filings(root) -> pl.DataFrame:
    from pathlib import Path
    p = Path(root) / "pit" / f"{FILINGS}.parquet"
    return pl.read_parquet(p) if p.exists() else pl.DataFrame()


def fetch(tickers: list[str], root, cache: RawCache, store: SeriesStore, fetcher_factory) -> dict[str, int]:
    """fetcher_factory(user_agent, min_interval_s) -> Fetcher. Returns rows added per ticker."""
    f = fetcher_factory(user_agent(), 0.15)
    now = datetime.now(UTC)
    body = f.get(TICKERS_URL)
    cache.put("edgar", body, TICKERS_URL, "json", now)
    ciks = parse_company_tickers(json.loads(body))
    added: dict[str, int] = {}
    for t in tickers:
        cik = ciks.get(t.upper())
        if cik is None:
            added[t] = -1                                  # not an SEC registrant (e.g. foreign ADR filer)
            continue
        now = datetime.now(UTC)
        sb = f.get(submissions_url(cik))
        cache.put("edgar", sb, submissions_url(cik), "json", now)
        filings = parse_submissions(json.loads(sb), t.upper())
        _append_filings(root, filings)
        fb = f.get(facts_url(cik))
        cache.put("edgar", fb, facts_url(cik), "json", now)
        facts = parse_companyfacts(json.loads(fb), t.upper(), accession_known_times(filings))
        added[t] = store.append(DATASET, facts, source="sec-edgar", retrieved_at=now)
    return added
