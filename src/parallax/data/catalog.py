"""Every dataset Parallax stores, where it comes from, when it is known, and what it can't tell you."""
from __future__ import annotations

CATALOG: dict[str, dict] = {
    "treasury_par": {
        "source": "US Treasury daily par yield curve (home.treasury.gov), public domain",
        "known": "obs date 18:00 ET",
        "caveats": ["Smoothed fitted curve: PCA residuals are mostly fitting noise, not tradeable mispricing.",
                    "Backfilled history assumes today's file equals what was first published."],
    },
    "fred": {
        "source": "FRED fredgraph.csv (H.15 series DGS*, T10Y*)",
        "known": "next federal business day 16:15 ET",
        "caveats": ["Constant-maturity (smoothed) yields: same fitting-noise caveat as the Treasury curve.",
                    "No ALFRED vintages pulled (needs an API key); H.15 yields are rarely revised."],
    },
    "xbrl": {
        "source": "SEC EDGAR XBRL company facts",
        "known": "acceptance time of the filing that reported the fact",
        "caveats": ["Reported (trailing) figures only: no consensus estimates.",
                    "Tags vary by company and over time; normalisation happens in Phase 3.",
                    "Only the most recent ~1000 filings per company are indexed."],
    },
    "edgar_filings": {
        "source": "SEC EDGAR submissions index",
        "known": "acceptance time (EDGAR clock read as Eastern)",
        "caveats": ["Index only; filing text is fetched on demand in Phase 7."],
    },
    "prices_yf": {
        "source": "yfinance (unofficial Yahoo Finance access)",
        "known": "session date 17:00 ET; intraday partial bars dropped",
        "caveats": ["Survivorship bias: delisted tickers are missing, so backtests overstate returns.",
                    "Raw prints reconstructed by undoing Yahoo's split adjustment.",
                    "Yahoo's terms restrict automated use: personal research only, never redistribute."],
    },
    "corp_actions": {
        "source": "yfinance splits and dividends",
        "known": "ex-date 09:30 ET",
        "caveats": ["Announcement dates are not available, so ex-date is used (conservative)."],
    },
    "prices_stooq": {
        "source": "Stooq daily CSV (fallback)",
        "known": "session date 17:00 ET",
        "caveats": ["UNAVAILABLE as of 2026-11: Stooq serves scripts a browser-verification page; not bypassed.",
                    "Provider-adjusted, not raw prints; survivorship bias as with yfinance."],
    },
    "options": {
        "source": "yfinance option chains, snapshotted daily from first fetch",
        "known": "download time",
        "caveats": ["History only exists from the day you start snapshotting.",
                    "Yahoo quotes can be stale or wide; Yahoo IV is reference only (recomputed in Phase 6).",
                    "ETF options (TLT/IEF) are a proxy: no swaption or cap vol surfaces in free data."],
    },
}
