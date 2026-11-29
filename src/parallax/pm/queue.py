"""Ticket queue: drafts -> PM accepts or dismisses (with reasons) -> exported for MANUAL entry -> PM marks
placed. Drafts come from verified theses (entries) and expired thesis horizons (exits). Systematic
signals are watch-only (shown in the brief, never drafted). Every draft runs through the real risk
checks. Nothing here can reach a broker. State: append-only JSONL."""
from __future__ import annotations

import json
import math
import uuid
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

from parallax.core.event_log import EventLog
from parallax.core.events import EventType
from parallax.data.series_store import SeriesStore
from parallax.risk.engine import RiskEngine
from parallax.risk.types import Portfolio, TradeTicket
from parallax.signals.returns import raw_panel

from .journal import decision
from .tickets import propose_ticket, to_csv


class TicketQueue:
    def __init__(self, path: str | Path, log: EventLog, engine: RiskEngine) -> None:
        self.path, self.log, self.engine = Path(path), log, engine

    def _append(self, **row) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps({"ts": datetime.now(UTC).isoformat(), **row}, default=str) + "\n")

    def _rows(self) -> list[dict]:
        return [json.loads(x) for x in self.path.read_text().splitlines() if x.strip()] if self.path.exists() else []

    def all(self) -> list[dict]:
        st: dict[str, dict] = {}
        for r in self._rows():
            if r["event"] == "drafted":
                st[r["id"]] = {k: r[k] for k in ("id", "kind", "source", "ticket", "risk", "direction")}
                st[r["id"]].update(status="drafted", note="")
            elif r["id"] in st:
                st[r["id"]]["status"] = r["event"]
                st[r["id"]]["note"] = r.get("note", "")
        return list(st.values())

    def get(self, i: str) -> dict:
        for d in self.all():
            if d["id"] == i:
                return d
        raise KeyError(i)

    def _draft(self, kind, source, ticket: TradeTicket, book: Portfolio, direction: str) -> str:
        d = propose_ticket(ticket, self.engine, book, self.log)
        i = uuid.uuid4().hex[:10]
        t = asdict(ticket)
        t["as_of"] = ticket.as_of.isoformat() if ticket.as_of else None
        self._append(event="drafted", id=i, kind=kind, source=source, ticket=t, direction=direction,
                     risk={"approved": d.approved, "reasons": d.reasons})
        return i

    def build(self, store: SeriesStore, book: Portfolio, now: datetime, position_pct: float = 0.025) -> list[str]:
        have = {d["source"] for d in self.all()}
        theses = {}
        for e in self.log.replay(as_of=now, types=[EventType.THESIS_WRITTEN]):
            theses[e.payload["thesis_id"]] = e.payload
        out = []
        for tid, p in theses.items():
            t, th = p["ticker"], p["thesis"]
            held = book.positions.get(t, 0.0)
            w = raw_panel(store, [t], now, "close").drop_nulls()
            if w.is_empty():
                continue
            px = float(w[t][-1])
            as_of = datetime.fromisoformat(p["as_of"])
            expired = as_of.date() + timedelta(days=int(th["horizon_days"])) < now.date()
            if held and expired and f"exit:{tid}" not in have:
                side = "sell" if held > 0 else "buy"
                tk = TradeTicket(t, side, abs(held), px, thesis_id=tid, as_of=now,
                                 rationale=f"thesis {tid} horizon ({th['horizon_days']}d) has passed")
                out.append(self._draft("exit", f"exit:{tid}", tk, book, th["direction"]))
            elif not held and not expired and f"thesis:{tid}" not in have:
                shares = math.floor(position_pct * book.nav / px)
                if shares < 1:
                    continue
                side = "buy" if th["direction"] == "long" else "sell"
                tk = TradeTicket(t, side, float(shares), px, thesis_id=tid, as_of=now, rationale=th["summary"][:200])
                out.append(self._draft("entry", f"thesis:{tid}", tk, book, th["direction"]))
        return out

    def _need(self, i: str, *states: str) -> dict:
        d = self.get(i)
        if d["status"] not in states:
            raise PermissionError(f"{i} is {d['status']}")
        return d

    def accept(self, i: str, rationale: str) -> None:
        d = self._need(i, "drafted")
        decision(self.log, "accept", d["ticket"]["symbol"], rationale, d["direction"], ref=i)
        self._append(event="accepted", id=i, note=rationale.strip())

    def dismiss(self, i: str, reason: str) -> None:
        d = self._need(i, "drafted")
        decision(self.log, "dismiss", d["ticket"]["symbol"], reason, d["direction"], ref=i)
        self._append(event="dismissed", id=i, note=reason.strip())

    def export(self, ids: list[str]) -> str:
        tickets = []
        for i in ids:
            t = dict(self._need(i, "accepted", "exported")["ticket"])
            t["as_of"] = datetime.fromisoformat(t["as_of"]) if t.get("as_of") else None
            t["caveats"] = tuple(t["caveats"])
            tickets.append(TradeTicket(**t))
        for i in ids:
            if self.get(i)["status"] == "accepted":
                self._append(event="exported", id=i)
        return to_csv(tickets)

    def mark_placed(self, i: str, fill_price: float, qty: float) -> None:
        """Record that the PM placed this trade at their broker (Parallax did not). Update the book separately."""
        d = self._need(i, "accepted", "exported")
        decision(self.log, "placed", d["ticket"]["symbol"],
                 f"PM placed manually: {d['ticket']['side']} {qty:g} @ {fill_price:.2f}", d["direction"], ref=i,
                 extra={"fill_price": fill_price, "qty": qty})
        self._append(event="placed", id=i, note=f"{qty:g} @ {fill_price:.2f}")
