# Equity relative value (Phase 3)

## PCA-regression signal (`signals/pca_rv.py`, after Avellaneda & Lee 2010)
For a basket and signal day t, using only returns in the 252-day window ending at t (prices
adjusted for splits/dividends known by t):
1. PCA on standardised returns; the top k=2 eigenportfolios are the common factors.
2. Regress each name on them; idiosyncratic return e = r − β·F (drift kept, so today's move shows).
3. Cumulate e into X, fit AR(1)/OU, s-score = (X_last − m)/σ_eq.
4. **Mean-reversion filter:** 0 < b < 1, half-life ≤ 30 days, **and Dickey-Fuller t < −2.87.**
5. |s| > 1.25 → "cheap/rich vs peers"; otherwise neutral. Never "buy"/"sell".

### Why the Dickey-Fuller test (added 2026-11-28, before any real-data run)
| Filter | Random walks wrongly passed (252d) | True OU φ=0.9 detected |
|---|---|---|
| half-life ≤ 30d (paper) | ~36% | — |
| + DF 5% | ~5% | ~97% (pure OU); ~75% in a realistic factor market |

Trade-off: fewer, more trustworthy signals; some real mean reversion is missed.

## Modes
- **Live:** latest data, params frozen in `config/signals.yaml`, every output logged
  (`research.signal_computed`), no performance statistics.
- **Research:** past dates only (holdout-guarded), any params, each run logged as a hypothesis trial.

## Cybersecurity peer valuation (`signals/fundamentals.py`)
TTM from SEC XBRL (tag fallbacks per period, Q4 = annual − 9M, cash flow from YTD differences,
four contiguous quarters required). EV = shares (split-adjusted after the count date) × price
+ debt − cash. Huber-robust regression of log(EV/Sales) on revenue growth and FCF margin;
premium measured leave-one-out. Needs ≥ 6 usable peers. Descriptive, not a fair value.

## Limits
Small baskets (PCA ≈ market + sector), survivorship (today's names), trailing numbers only,
foreign filers lack XBRL, no performance claims until Phase 4.
