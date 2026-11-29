# What free public data can and can't do

| Need | Free source | Limit |
|---|---|---|
| Treasury curve | Treasury.gov par yields, FRED (DGS*) | Smoothed/interpolated: PCA residuals are mostly fitting noise |
| Bond-level prices | none: TreasuryDirect (FedInvest) robots.txt disallows all automated agents, so it is not used | No bond-level RV; only the smoothed par curve |
| Auction results | Treasury FiscalData API (open, public domain) | Used as test fixtures for bond maths |
| Equity prices | yfinance (Stooq now blocks scripts with a browser check) | No delisted names (survivorship bias); adjusted history is restated, not point-in-time; yfinance is unofficial and subject to Yahoo's terms |
| Fundamentals | SEC EDGAR XBRL company facts | Point-in-time via filing date; trailing only, no consensus estimates |
| Filings / news | EDGAR 10-K/10-Q/8-K text; GDELT headlines (no article text, no tone) | No licensed transcripts; headlines are leads only; GDELT rate-limits to 1 request / 5s |
| Borrow | none | Enter by hand from your broker |
| Option chains | yfinance snapshots (TLT, IEF), from first fetch onward | No history before you start; quotes can be stale |
| Rates vol | none (no swaption/cap surfaces, MOVE not free) | Pricers are exact; implied inputs must be entered by hand |

Consequences: equity backtests overstate returns (survivorship), curve RV signals on CMT data
are research-only, and fixed-income tickets are research-only at a ~$15k book.

## Point-in-time rules (Phase 2)
Every stored value carries `known_time`; research reads only through `SeriesStore.as_of(ts)`.

| Dataset | known_time |
|---|---|
| treasury_par | obs date 18:00 ET |
| fred (H.15) | next federal business day 16:15 ET |
| prices_yf | session 17:00 ET; partial intraday bars dropped |
| corp_actions | ex-date 09:30 ET |
| xbrl | acceptance time of the reporting filing; restatements become new vintages |
| options | download time |

Backfill assumption: the first time we download a historical value, we assume it equals what
was originally published. Later changes are stored as new vintages known at download time.
yfinance prices are split-adjusted by Yahoo; we undo that and re-adjust as of each date.
