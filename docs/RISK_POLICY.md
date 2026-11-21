# Risk policy (the "platform" you impose on yourself)

All limits live in `config/risk_limits.yaml`. Numbers there are placeholders.

- **Pre-trade checks** (single-name, gross, net, ADV participation, daily loss, thesis required, red-team required above size).
- **Drawdown ladder:** soft stop cuts the gross cap; hard stop allows only risk-reducing orders.
- **Kill switch:** file-backed, survives restarts, released only by an explicit manual command.
- **Change control:** limit changes happen via commit + 24h cool-off, never intraday, and never after a loss on the same day.
- **Reconciliation:** broker vs internal positions after every fill batch; any mismatch engages the kill switch.
- **Always allowed:** orders that reduce risk.

## To decide before live
Borrow/short-availability handling · earnings-event position caps · factor exposure bands (`factors.yaml`) as hard vs soft limits · gap-risk rules for overnight holds.
