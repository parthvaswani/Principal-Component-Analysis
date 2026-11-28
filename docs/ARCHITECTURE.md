# Architecture

```
Public sources (Treasury, FRED, FedInvest, EDGAR/XBRL, prices, free news)
        │  ingestion (Phase 2), cached locally with known_time
        ▼
 Point-in-time store  ◄── append-only event log (JSONL; Postgres optional)
        │
        ├──► Quant signals (deterministic): equity PCA-regression RV, curve PCA, FI analytics
        │        every parameter combo ──► hypothesis registry; holdout guard on eval dates
        │
        ├──► Agents: sector analyst (cited theses), FI RV analyst, quant researcher,
        │            red team (different model family). Agents never produce numbers.
        ▼
 Trade TICKET (symbol, side, qty, ref price, thesis, as-of, caveats)
        │
        ▼
 Risk engine (deterministic, no LLM/network) ──► within limits / rejected + reasons
        │
        ▼
 YOU (PM): UI / morning brief, decision journal ──► you place the trade at your broker by hand
        │
        └── you update state/book.yaml from your statement ──► next day's risk checks
```

There is no broker connection in either direction. Positions come back in only as a book
file you edit.

## Coverage
- **Physical AI / AV** (live book): AV software, lidar/radar, compute & semis, China robotaxi ADRs, robotics, tier-1 suppliers. `config/universe.yaml`.
- **Cybersecurity** (research basket, Phase 3): PCA relative value vs peers + a cited explanation of what each company sells (endpoint, network, identity, cloud/SASE, SecOps, data security).
- **Fixed income** (research desk): curve PCA, DV01-neutral butterflies, duration/convexity/KRDs, Bachelier/Black implied vs realized vol.
