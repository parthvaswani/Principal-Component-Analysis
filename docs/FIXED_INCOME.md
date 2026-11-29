# Fixed-income analytics (Phase 5): research only

Nothing here is executable at a ~$15k account. `FITicket` cannot be constructed as anything
but research-only, and has no path to a broker.

## Bond maths (`fixed_income/bonds.py`)
Treasury notes/bonds: semiannual, end-of-month schedules, Act/Act (ICMA) accrual, T+1 settlement
on the Fed calendar. Two yield conventions:
- **treasury** (default): simple interest over the fractional first period, as in Treasury's
  auction formula (31 CFR 356 App. B). Reproduces all 16 real 2024 auction prices in the test
  fixture (FiscalData, public domain), including reopenings, to 1e-4 per 100.
- **street**: compounds the fractional period. Identical on coupon dates.
Analytic modified/Macaulay duration, DV01, convexity (checked against finite differences); bills.

## Curve (`fixed_income/curve.py`)
PCHIP on par yields → semiannual nodes → bootstrapped discount factors → zero and forward rates.
Par bonds reprice to 100. Key-rate durations use triangular par-curve bumps at 3M/1/2/5/7/10/20/30y
(they sum to the effective duration). Par-rate KRDs of coupon bonds can be slightly negative at short
keys; that is expected for par-curve bumps.

## Butterflies (`fixed_income/butterfly.py`)
2s5s10s and 5s10s30s on the par curve: level (bp), trailing z, 50/50 DV01 and PCA (level+slope
neutral, trailing-window loadings) wing weights, 3-month roll-down, face amounts per $10/bp, and a
Micro Treasury Yield futures sizing reference. No repo data: carry = roll-down only.

## Curve-PCA residual: out-of-sample test (`fixed_income/curve_oos.py`)
Pre-registered grid (window 120 / 250, k=3, lookback 20, horizon 20, 2000–2024, 3M–20Y; 30Y
excluded because it was not issued 2002–2006). Label = residual **flow** over the next 20 days.

**Design flaw found and fixed:** the original module measured "richness" as a rolling 20-day sum of
residuals. Its change over the next 20 days contains minus itself, so it "reverts" mechanically even
for pure noise (IC ≈ 0.64 on random walks). The same flaw made `curve-pca` half-lives always short.
Both now use residual flow / the full running sum.

First result (2026-11-29, trials #10–11): pooled reversion IC ≈ +0.09 (pooled t ≈ 4.5, but that
ignores correlation across 9 related tenors; roughly t ≈ 1.5 after adjusting). Only 6M (t ≈ 3) and
possibly 10Y clear t > 2 on their own. Half-lives of the running residual are long (46–895 days).
Reading: weak, fragile reversion consistent with smoothing artifacts in a fitted curve. Not a trade.

## Data
Treasury par curve (home.treasury.gov, robots allow) and FRED (robots allow the CSV path; 1s crawl
delay honoured). **FedInvest is not used:** TreasuryDirect's robots.txt disallows all automated
agents, so there are no free bond-level prices and no on-the-run/off-the-run analysis.
