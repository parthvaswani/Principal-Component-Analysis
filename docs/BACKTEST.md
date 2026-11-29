# Backtester (Phase 4)

`parallax backtest --basket live|cybersecurity --scale small|large` · UI: Backtest tab.
One-shot holdout test (CLI only, never run by the assistant):
`parallax holdout-eval --reason "..." --i-understand-this-burns-the-holdout`.

## Mechanics
- Day loop over sessions up to `backtest.end` (2024-12-31, the day before the holdout).
- Performance is measured from the first day the signal can exist (k+2 names with a full window).
- Signal at the close with the same `signal_table` as live; fills at the **next open** ± half-spread.
- Every ticket goes through the live `RiskEngine` (single-name, gross/net, drawdown ladder).
  The hard drawdown stop halts new risk permanently, as it would live until the PM intervenes.
- Rules (pre-registered in `config/signals.yaml`): enter |s| > 1.25; exit longs at s > −0.50,
  shorts at s < +0.75, or when the name stops passing the mean-reversion filter; 2.5% NAV per name.
- Costs (`config/costs.yaml`): $0.005/share, $1 min, 1% cap; Corwin–Schultz half-spread (2bp floor);
  0.5%/yr borrow unless overridden per name.
- Corporate actions on ex-dates: splits rescale shares, longs receive / shorts pay dividends.
- Point-in-time: returns are built from raw closes plus ex-date actions, so the fast path equals the
  strict per-day path exactly; "auto" switches to strict when the store holds revisions.

## Multiple testing
Every run is a trial in `state/hypotheses.jsonl` (distinct parameter sets are counted) and its
metrics go to `state/backtests.jsonl`. Deflated Sharpe uses that count and the variance of Sharpe
across recorded runs.

## First results (2026-11-29, pre-registered params, real data)
| Run | From | Return | Sharpe | Max DD | DSR | Trips | P&L before costs | Costs |
|---|---|---|---|---|---|---|---|---|
| AV, $15k | 1992-12 | −6.6% | −0.47 | 7.6% | 0.000 | 224 | +$71 | $1,057 |
| AV, $1M | 1992-12 | −4.5% | −0.27 | 6.0% | 0.006 | 321 | +$20k | $65k |
| Cyber, $15k | 2010-11 | −2.1% | −0.35 | 2.1% | 0.038 | 96 | +$97 | $404 |
| Cyber, $1M | 2010-11 | −0.8% | −0.12 | 1.3% | 0.128 | 97 | +$9k | $17k |

Reading: no edge after costs. Before costs the signal is roughly break-even; costs decide the sign.
Exposure is tiny (the Dickey-Fuller filter passes few names), and the "AV basket" before ~2019 is
mostly old industrial/semiconductor names, with survivorship bias on top. The $15k AV run hit the
7.5% hard drawdown stop and stayed halted. The trial count is 8 because the first four runs (before
the start-day fix) are also in the log: they stay there.
