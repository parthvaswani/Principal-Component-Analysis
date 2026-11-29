# Roadmap (nine phases)

Each phase: plan → PM approval → tests first → implement → pytest + ruff → plain-language write-up.

1. **Ticket-only refactor + guardrails + UI shell.** ✅ `execution/` removed; `TradeTicket`; no-execution and risk-purity tests; hash-chained hypothesis registry; locked holdout; JSONL event log; Streamlit shell.
2. **Point-in-time data layer.** ✅ Treasury par curve, FRED H.15, EDGAR submissions + XBRL, yfinance bars + splits/dividends, daily TLT/IEF option snapshots; immutable raw cache; Parquet store with vintages. (FedInvest moved to Phase 5.)
3. **Equity PCA-regression RV.** ✅ PCA-regression s-scores with a Dickey-Fuller mean-reversion filter; live (frozen params) vs research (holdout-guarded) modes; cybersecurity peer valuation from XBRL (robust, leave-one-out). See docs/EQUITY_RV.md.
4. **Backtester.** ✅ Event replay with next-open fills, the live risk engine, commissions/spread/borrow, corporate actions, fast = strict PIT paths, deflated Sharpe from the trial log, one-shot holdout-eval. First result: no edge after costs (docs/BACKTEST.md).
5. **Fixed-income analytics.** ✅ Treasury bond maths matching real auction prices, curve bootstrap, key-rate durations, 50/50 and PCA butterflies, pre-registered curve-PCA out-of-sample test (weak, fragile reversion). FedInvest dropped (robots.txt). See docs/FIXED_INCOME.md.
6. **Vol.** ✅ Bachelier/Black pricers and greeks, arbitrage-checked implied-vol solvers, realized-vol estimators, TLT/IEF snapshot surfaces, implied vs realized, hand-entered vols, daily-job template. See docs/VOL.md.
7. **Analyst agent + news.** ✅ Point-in-time filings (10-K/10-Q sections, earnings 8-Ks) and GDELT headlines; Claude analyst with structured outputs; cited theses and cybersecurity service profiles; deterministic citation + number verifiers; FI note; spend guard. See docs/RESEARCH.md.
8. **Red team + quant researcher.** ✅ Red team on a local Ollama model (different family, enforced), deterministic crowding stats, reviews gate tickets (reject needs a written PM override); quant researcher with a typed menu, PM approval, caps, logged trials, verified memo. See docs/RED_TEAM_QUANT.md.
9. **PM cockpit.** ✅ Deterministic morning brief, ticket queue (drafts → accept/dismiss → export → placed), book editor, decision journal with ex-post outcome review, UI reorganised around the daily loop. See docs/PM_COCKPIT.md.
