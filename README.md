# Parallax

An AI-native operating system for a **single-PM fundamental long/short pod** focused on
**physical AI and autonomous vehicles**. You are the portfolio manager. Agents fill the
analyst, red-team, quant-research and dev roles. Deterministic code owns risk and execution.

> **Agents propose. Deterministic code disposes. You decide.**

## Principles
1. **Event log is the source of truth.** Append-only; every data arrival, agent call (prompt hash + model), thesis, risk decision, order, fill and PM decision is an event.
2. **Point-in-time or it didn't happen.** Research code reads documents only through `PITStore.as_of(...)`, keyed on `known_time`.
3. **No LLM in `risk/` or `execution/`.** Limits are config, versioned in git, and not editable intraday.
4. **No source, no thesis.** Citations are verified verbatim against the document; fabricated citations raise.
5. **Same engine in backtest and live.** Only the clock, data source and broker change.
6. **You are the bottleneck by design.** The interface is a morning brief and a ranked idea queue, not a firehose.

## Layout
```
config/        risk_limits.yaml, universe.yaml, factors.yaml
db/migrations/ Postgres + Timescale + pgvector schema (append-only events table)
src/parallax/
  core/        event schema + event log
  data/        EDGAR, transcripts, market data, point-in-time store   (skeletons)
  research/    analyst + red-team agents, thesis schemas, LLM client
  risk/        deterministic pre-trade checks, drawdown ladder         (working + tested)
  execution/   order manager, broker interface, paper broker, kill switch (working)
  backtest/    event-replay backtester, hypothesis registry            (skeleton)
  pm/          morning brief, decision journal                         (skeleton)
  fixed_income/ yield-curve PCA rich/cheap research module               (working + tested)
tests/
docs/          ARCHITECTURE.md, RISK_POLICY.md, ROADMAP.md
```

## Quickstart
```bash
cp .env.example .env
make up            # Postgres + Timescale + pgvector
make install
make db            # apply migrations
make test
parallax kill "testing"   # engage the kill switch
parallax release
```

## Status
Working: yield-curve PCA study (docs/FIXED_INCOME_PCA.md), event schema/log, risk engine + drawdown ladder, kill switch, OMS + paper broker, citation verification.
Skeleton: ingestion, backtester, morning brief, Postgres replay.
See `docs/ROADMAP.md`.

## Disclaimer
Research software, not investment advice. Paper trade first. Managing outside capital
may trigger adviser/fund regulation, so consult a fund formation attorney.
