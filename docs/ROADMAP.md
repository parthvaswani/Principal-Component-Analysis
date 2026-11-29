# Roadmap (nine phases)

Each phase: plan → PM approval → tests first → implement → pytest + ruff → plain-language write-up.

1. **Ticket-only refactor + guardrails + UI shell.** ✅ `execution/` removed; `TradeTicket`; no-execution and risk-purity tests; hash-chained hypothesis registry; locked holdout; JSONL event log; Streamlit shell.
2. **Point-in-time data layer.** ✅ Treasury par curve, FRED H.15, EDGAR submissions + XBRL, yfinance bars + splits/dividends, daily TLT/IEF option snapshots; immutable raw cache; Parquet store with vintages. (FedInvest moved to Phase 5.)
3. **Equity PCA-regression RV.** ✅ PCA-regression s-scores with a Dickey-Fuller mean-reversion filter; live (frozen params) vs research (holdout-guarded) modes; cybersecurity peer valuation from XBRL (robust, leave-one-out). See docs/EQUITY_RV.md.
4. **Backtester.** ✅ Event replay with next-open fills, the live risk engine, commissions/spread/borrow, corporate actions, fast = strict PIT paths, deflated Sharpe from the trial log, one-shot holdout-eval. First result: no edge after costs (docs/BACKTEST.md).
5. **Fixed-income analytics.** Bond pricing, DV01, duration, convexity, key-rate durations, DV01-neutral butterflies, curve PCA on real data.
6. **Vol.** Bachelier/Black pricers, implied-vol solver, realized vol, implied-vs-realized (implied inputs manual).
7. **Analyst agent + news.** Cited theses, cybersecurity service classification from 10-K text, 8-K / press-release / GDELT ingestion, numeric-claim verifier.
8. **Red team + quant researcher.** Red team on a different model family; quant researcher proposes hypotheses that only run through deterministic code and the registry.
9. **PM cockpit.** Morning brief, decision journal, full UI, ticket queue.
