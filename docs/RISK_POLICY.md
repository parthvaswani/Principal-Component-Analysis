# Risk policy (the "platform" you impose on yourself)

All limits live in `config/risk_limits.yaml`. Numbers there are placeholders. At a ~$15k book,
8% single-name is about $1,200 per position.

- **Ticket checks** (single-name, gross, net, ADV participation, daily loss, thesis required, red-team required above size). "Within limits" means a ticket may be shown to you, not that you should trade it.
- **Drawdown ladder:** soft stop cuts the gross cap; hard stop allows only risk-reducing tickets.
- **Kill switch:** file-backed, survives restarts. Engage from CLI or UI; release only via `parallax release`.
- **Change control:** limit changes happen via commit + 24h cool-off, never intraday, and never after a loss on the same day.
- **Book reconciliation:** you update `state/book.yaml` from your broker statement. Parallax never reads from or writes to a broker.
- **Red team:** above the review threshold a verified red-team review is required (looked up in the event log, not self-declared). A `reject` verdict blocks new risk until you log an override with a written reason.
- **Always allowed:** tickets that reduce risk.

## Account realities at this size
- Shorting needs a margin account; borrow availability and fees are not in free data (enter them by hand).
- US margin accounts under $25k are subject to pattern-day-trader rules.
- Fixed-income tickets are research-only at this size.

## To decide
Borrow handling · earnings-event caps · factor bands (`factors.yaml`) hard vs soft · overnight gap rules.
