# What free public data can and can't do

| Need | Free source | Limit |
|---|---|---|
| Treasury curve | Treasury.gov par yields, FRED (DGS*) | Smoothed/interpolated: PCA residuals are mostly fitting noise |
| Bond-level prices | TreasuryDirect FedInvest (end of day) | Not tradeable quotes; no repo/financing |
| Equity prices | yfinance, Stooq | No delisted names (survivorship bias); adjusted history is restated, not point-in-time; yfinance is unofficial and subject to Yahoo's terms |
| Fundamentals | SEC EDGAR XBRL company facts | Point-in-time via filing date; trailing only, no consensus estimates |
| Filings / news | EDGAR 8-K, company press RSS, GDELT | No licensed transcripts; news coverage uneven |
| Borrow | none | Enter by hand from your broker |
| Rates vol | none (no swaption/cap surfaces, MOVE not free) | Pricers are exact; implied inputs must be entered by hand |

Consequences: equity backtests overstate returns (survivorship), curve RV signals on CMT data
are research-only, and fixed-income tickets are research-only at a ~$15k book.
