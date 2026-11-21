# Architecture

```
External sources (EDGAR, transcripts, news, market data)
        │  ingestion workers (async Python)
        ▼
 Point-in-time store (Postgres/Timescale + pgvector)  ◄── append-only event log
        │
        ▼
 Research agents (analyst per sub-sector, red team)  ──► Thesis (cited, with kill criteria)
        │
        ▼
 YOU (PM): morning brief, idea queue, sizing, decision journal
        │  proposed order
        ▼
 Order manager ──► Risk engine (deterministic, can reject anything) ──► Broker
        ▲                                                                  │
        └────────────── fills + reconciliation (mismatch ⇒ kill switch) ◄──┘
```

## Sub-sector coverage (analyst agents)
AV software/platforms · lidar/radar/sensors · compute & semis · China robotaxi ADRs ·
industrial/humanoid robotics · tier-1 suppliers. Universe in `config/universe.yaml`.

## Why not C++ / shared memory yet
Equities L/S at this scale is not latency-bound. Start in Python (polars/numpy); profile
before porting anything.
