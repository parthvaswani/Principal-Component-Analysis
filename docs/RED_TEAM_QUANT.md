# Red team and quant researcher (Phase 8)

## Red team (`research/red_team.py`)
- Runs on a **local open-weights model via Ollama** (`config/research.yaml: red_team`), a different model
  family from the Claude analyst. Same-family configs raise `SameFamilyError`. Free and private.
- Input: a verified thesis (by id from the event log), documents known at its as-of, the analyst's
  deterministic facts, and **deterministic crowding stats** (`research/crowding.py`: 60-day correlation
  with each held position, beta to the basket's first principal component, gross share after the trade).
- Output points: counterargument / wrong_if / crowding. Cited points must quote verbatim (point-in-time)
  and their numbers must be supported; uncited points are kept but labelled **speculative**; failing points
  are labelled and excluded. A review counts (status ok) only if at least one counterargument survives.
- Logged as `research.red_team_review` with model, family and crowding.

### Effect on tickets
`propose_ticket` looks up the latest verified review for the ticket's thesis in the event log (the old
checkbox is gone). Above `red_team_required_above_pct` a review is required. A **reject** verdict blocks new
risk at any size until the PM logs an override with a written reason (`parallax journal-override`), which
is a permanent `pm.decision` record. `risk/` stays pure: the review arrives as data (`RedTeamStatus`).

### Setup (once)
Install Ollama from ollama.com (or `brew install ollama`), then `ollama pull qwen2.5:14b` (or any model you
prefer; set it in `config/research.yaml`) and keep `ollama serve` running.

## Quant researcher (`research/quant.py`)
- Claude proposes variants **only from a typed menu** (PCA-RV backtest params; curve-PCA OOS params) with
  ranges and a required rationale; it cannot write code. Out-of-menu, out-of-range, or holdout-touching
  proposals are recorded as invalid.
- **PM approval required** for each run; deterministic code runs it (`research/quant_runner.py`) and logs
  a hypothesis trial, so the deflated Sharpe's trial count grows. Caps: 5 proposals per batch, 20 runs per
  UTC month. Past results shown to the agent exclude any holdout evaluation; it cannot reach holdout-eval.
- Memo: every number must match the run results (number verifier).
- State: append-only `state/quant.jsonl`.

## Limits
A different family reduces shared blind spots but both models learned from similar public text. The menu,
caps and deflated Sharpe make overfitting visible and costly, not impossible. A local model's critiques
are weaker than a frontier model's.
