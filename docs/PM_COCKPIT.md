# PM cockpit (Phase 9)

Daily loop: **Brief → Queue → (place trades yourself at your broker) → Book → Journal.**

## Morning brief (`parallax brief`, UI "Brief" tab; saved to `state/briefs/YYYY-MM-DD.md`)
Deterministic (no LLM): same inputs and time give the same page.
1. Book: NAV, gross/net, drawdown state, kill switch, day P&L split into factor (basket PC1) and
   idiosyncratic parts (PCA approximation, not a commercial risk model), largest positions.
2. Thesis monitor: days left on each thesis horizon, kill criteria, red-team verdict/override, new
   filings since the thesis ("evidence to review"), next earnings **estimated** from 8-K cadence.
3. Idea pipeline: recent verified theses, queue drafts awaiting you, quant proposals awaiting approval,
   systematic PCA-RV labels (**watch-only**: the backtest showed no edge after costs).
4. Rates & vol (research only): fly levels/z, TLT implied vs realized.
5. System health: data freshness (stale flags), hypothesis-log hash chain, LLM spend today, setup checklist.

## Ticket queue (`parallax queue build|list|accept|dismiss|export|placed`, UI "Queue")
Drafts from verified theses (entry, 2.5% NAV, whole shares) and expired horizons (exit). Each draft runs
through the risk checks and the red-team gate. Accept/dismiss need a written reason (journaled). Export
gives CSV for manual entry. "Placed" records that YOU placed it; then update your book.

## Book editor (UI "Book & risk")
Enter cash, positions and prices from your broker statement; saved to `state/book.yaml` (gitignored)
with a `pm.book_snapshot` event recording what changed. Parallax never reads or writes a broker.

## Decision journal (`parallax journal review`, UI "Journal")
Accept, dismiss, override and placement entries with the reason written at the time, plus EX-POST
returns 5/21/63 sessions later (direction-adjusted) and the red-team override track record.
