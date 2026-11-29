"""Trade tickets: the ONLY output Parallax produces for the book.

propose_ticket() runs the deterministic risk engine and logs the verdict. It never touches a
broker. to_text()/to_csv() render the ticket so the PM can enter it manually.
"""
from __future__ import annotations

import csv
import io
from dataclasses import asdict
from datetime import UTC, datetime

from parallax.core.event_log import EventLog
from parallax.core.events import Event, EventType
from parallax.risk.engine import Decision, RiskEngine
from parallax.risk.types import Portfolio, RedTeamStatus, TradeTicket

CSV_FIELDS = ["as_of", "symbol", "side", "qty", "ref_price", "notional", "thesis_id",
              "red_team_done", "rationale", "caveats"]


def _require_as_of(t: TradeTicket) -> datetime:
    if t.as_of is None:
        raise ValueError(f"ticket {t.symbol} has no as_of: cannot export a ticket without a data timestamp")
    return t.as_of


def red_team_status(log: EventLog, thesis_id: str | None) -> RedTeamStatus | None:
    """Latest verified (status ok) review for the thesis, and whether the PM overrode it afterwards."""
    if not thesis_id:
        return None
    reviews = [e for e in log.replay(types=[EventType.RED_TEAM_REVIEW])
               if e.payload.get("thesis_id") == thesis_id and e.payload.get("status") == "ok"]
    if not reviews:
        return None
    last = reviews[-1]
    overridden = any(e.payload.get("action") == "override_red_team" and e.payload.get("thesis_id") == thesis_id
                     and e.known_time >= last.known_time for e in log.replay(types=[EventType.PM_DECISION]))
    return RedTeamStatus(last.payload["verdict"], overridden)


def propose_ticket(ticket: TradeTicket, engine: RiskEngine, pf: Portfolio, log: EventLog,
                   adv_shares: dict[str, float] | None = None) -> Decision:
    """Red-team status is looked up in the event log; a checkbox on the ticket is not trusted."""
    rt = red_team_status(log, ticket.thesis_id)
    d = engine.check(ticket, pf, adv_shares, red_team=rt)
    now = datetime.now(UTC)
    payload = asdict(ticket)
    payload["as_of"] = ticket.as_of.isoformat() if ticket.as_of else None
    log.append(Event(type=EventType.TICKET_PROPOSED, event_time=now, known_time=now, source="risk",
                     payload={"ticket": payload, "approved": d.approved, "reasons": d.reasons,
                              "dd_state": d.dd_state.value,
                              "red_team": None if rt is None else {"verdict": rt.verdict,
                                                                   "overridden": rt.overridden}}))
    return d


def to_text(t: TradeTicket) -> str:
    as_of = _require_as_of(t)
    lines = [
        "PARALLAX TRADE TICKET — enter manually at your broker; Parallax does not place orders",
        f"  {t.side.upper()} {t.qty:g} {t.symbol} @ ref {t.ref_price:.2f}  (notional ${t.notional:,.2f})",
        f"  data as of: {as_of.isoformat()}",
        f"  thesis: {t.thesis_id or '-'}   red team: {'done' if t.red_team_done else 'not done'}",
        f"  rationale: {t.rationale or '-'}",
        "  caveats:",
        *[f"    - {c}" for c in t.caveats],
    ]
    return "\n".join(lines)


def to_csv(tickets: list[TradeTicket]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    w.writeheader()
    for t in tickets:
        w.writerow({"as_of": _require_as_of(t).isoformat(), "symbol": t.symbol, "side": t.side,
                    "qty": f"{t.qty:g}", "ref_price": f"{t.ref_price:.4f}", "notional": f"{t.notional:.2f}",
                    "thesis_id": t.thesis_id or "", "red_team_done": t.red_team_done,
                    "rationale": t.rationale, "caveats": " | ".join(t.caveats)})
    return buf.getvalue()
