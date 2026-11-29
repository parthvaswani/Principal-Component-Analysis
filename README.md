# Parallax

A research system for a **single-PM long/short pod**: physical AI / autonomous vehicles (the
live book, ~$15k), a cybersecurity research basket, and a fixed-income research desk. You are
the portfolio manager. AI agents fill the analyst, quant-researcher, fixed-income RV and
red-team roles. A deterministic risk engine (not an agent) checks every proposal.

> **Agents propose. Deterministic code checks. You decide, and you place every trade yourself.**

Parallax outputs **trade tickets**. It has no order placement and no broker write access, and
tests (`tests/test_no_execution.py`) fail if anyone adds them.

## Principles
1. **Tickets, not orders.** The pipeline ends at a ticket you enter at your broker by hand.
2. **Numbers come from code.** No LLM calls and no network in `risk/` (`tests/test_risk_purity.py`). Agents may only cite numbers that deterministic code or a source document produced.
3. **Point-in-time or it didn't happen.** Data is keyed on `known_time`. Every signal has a test that perturbs the future and asserts the past doesn't move.
4. **Every hypothesis is logged.** `state/hypotheses.jsonl` is append-only and hash-chained. A locked holdout (`config/holdout.yaml`) can only be opened with a logged reason.
5. **No source, no thesis.** Citations are checked verbatim against the document.
6. **Honest limits.** Free data has real gaps; see `docs/DATA_LIMITS.md`. Fixed-income tickets are research-only at this size.

## Layout
```
config/        risk_limits, universe, factors, holdout, signals (frozen params), book.example
src/parallax/
  core/         event schema + append-only event log (memory / JSONL / Postgres)
  risk/         deterministic ticket checks, drawdown ladder, kill switch   (working + tested)
  pm/           morning brief, ticket queue, book editor, journal, attribution (working + tested)
  backtest/     registry, holdout guard, cost model, simulated account, replay engine (working + tested)
  fixed_income/ bond maths, curve + KRDs, butterflies, curve PCA + OOS test (working + tested, research only)
  research/     analyst, red team (Ollama), quant researcher, verifiers     (working + tested)
  data/         PIT Parquet store, raw cache, known_time rules, sources     (working + tested)
  signals/      equity PCA-regression RV, XBRL fundamentals + peer valuation (working + tested)
  vol/          Bachelier/Black, implied/realized vol, snapshot surfaces    (working + tested, research only)
  ui/           local Streamlit app (all phases)
tests/
docs/          ARCHITECTURE, RISK_POLICY, ROADMAP, DATA_LIMITS, FIXED_INCOME_PCA
```

## Quickstart
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,ui,data,agents]"
pytest -q && ruff check src tests
cp config/book.example.yaml state/book.yaml   # then edit by hand from your broker statement
parallax ticket-check MBLY buy 50 12.40 --thesis-id t1 --rationale "test"
parallax curve-pca                # synthetic demo; logged to the hypothesis registry
parallax fetch treasury && parallax fetch fred && parallax fetch prices
parallax fetch options            # run daily to build an implied-vol history
export SEC_USER_AGENT='Your Name you@example.com' && parallax fetch edgar
parallax data-status
parallax rv --basket live          # frozen params; add --research --as-of YYYY-MM-DD to explore
parallax valuation                 # cybersecurity peer valuation (after fetch edgar)
parallax backtest --basket live --scale small   # logged trial; see docs/BACKTEST.md
parallax bond --coupon 4.25 --maturity 2034-11-15 --yield 4.30
parallax flies && parallax curve-oos   # research only; see docs/FIXED_INCOME.md
parallax vol-surface --ticker TLT && parallax vol-compare --ticker TLT   # see docs/VOL.md
parallax fetch filings && parallax fetch news && parallax analyst CRWD --yes   # paid; docs/RESEARCH.md
parallax red-team <thesis_id>          # local Ollama; docs/RED_TEAM_QUANT.md
parallax quant propose --yes && parallax quant approve <id> && parallax quant run <id>
parallax brief                    # morning brief (also the first UI tab)
parallax queue build && parallax queue list
parallax ui                       # local research UI
parallax kill "reason" ; parallax release
```

## Status
See `docs/ROADMAP.md` for the nine phases. Phases 1 (ticket-only refactor, guardrails, UI), 2 (point-in-time data), 3 (equity relative value), 4 (backtester), 5 (fixed-income analytics), 6 (vol), 7 (analyst agent), 8 (red team + quant researcher) and 9 (PM cockpit) are done: all nine phases.

## Disclaimer
Research software, not investment advice. Managing outside capital may trigger adviser/fund
regulation. Public data only; nothing from any employer.
