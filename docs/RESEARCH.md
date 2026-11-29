# Research agents (Phase 7)

> Agents argue. Deterministic code verifies. The PM decides.

## Sources (point-in-time, `data_cache/docs/documents.parquet`)
- **SEC filings** (`parallax fetch filings`, needs `SEC_USER_AGENT`): 10-K Business / Risk Factors / MD&A,
  10-Q MD&A, and earnings 8-Ks (item 2.02, exhibit 99.1 press release). `known_time` = EDGAR acceptance.
- **Headlines** (`parallax fetch news`): GDELT DOC API (credit: The GDELT Project). Headline, URL, first-seen
  time only; no tone in article-list mode; full article text is never fetched. Leads only: never citable.
  GDELT allows one request per 5s; requests are spaced 6s and never retried faster. Short single-word
  names are sent unquoted (GDELT rejects short quoted phrases).
- No transcripts (no free licensed source).

## Analyst (`research/analyst.py`)
`claude-opus-5-5`, effort high, structured outputs (JSON schema), server-side refusal fallback (beta)
on by default, filings in a cached prefix. Passages chosen by BM25 from documents known at as-of.
- **Thesis**: long/short, summary, variant view, catalysts, kill criteria, horizon, citations, or
  `no_thesis` with a reason (a valid answer). No confidence field.
- **Service profile** (cybersecurity): categories from a fixed list, revenue model, customer segments,
  why it matters for the investment case; every category needs verified evidence.
- **FI note** (`research/fi_note.py`): prose over deterministic fly / curve-PCA / vol facts only.

## Verifiers (`research/verify.py`), deterministic
1. Citations: document was provided, known at as-of, not a headline, passage verbatim (normalised).
2. Numbers: every number in the prose must be in a cited passage or the deterministic facts, with
   honest rounding ($4,234.5m supports "$4.2bn", not "$4.3bn"). Years, form names, item and quarter
   labels and tenor names are ignored.
Failures are logged as `research.thesis_rejected`; passes as `research.thesis_written` (thesis_id can
back a TradeTicket). Every call is logged with prompt hash, model served, tokens and cost.

## Cost control
Opus 5.5: $4 / $20 per M tokens; ~120k chars of filings ≈ 30k tokens ≈ $0.25–0.50 per thesis.
`SpendGuard` caps calls and dollars per UTC day (`config/research.yaml`: 20 calls, $5). CLI calls need
`--yes`; the UI needs an explicit cost acknowledgement. Tests never call the API (fake client).

## Limits
- A well-cited thesis can still be wrong: Phase 8 adds a red team on a different model family.
- Documents are point-in-time, but the model's training data may include later events: theses for past
  dates are not backtestable.
- Filing section parsing is heuristic (longest "Item N" span); unusual layouts can yield empty sections.
