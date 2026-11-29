"""Pre-trade risk checks on trade TICKETS. Agents propose; this module disposes; the PM decides.

Approval means "this ticket is inside your limits", not "trade this". Parallax never places
orders: the PM enters every approved ticket at the broker by hand.

No LLM calls and no network in this package (enforced by tests/test_risk_purity.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .drawdown import DDState, drawdown_state
from .killswitch import KillSwitch
from .limits import Limits
from .types import Portfolio, RedTeamStatus, TradeTicket

_UNSET = object()


@dataclass
class Decision:
    approved: bool
    reasons: list[str] = field(default_factory=list)
    dd_state: DDState = DDState.NORMAL


class RiskEngine:
    def __init__(self, limits: Limits, kill: KillSwitch) -> None:
        self.limits = limits
        self.kill = kill

    def check(self, ticket: TradeTicket, pf: Portfolio, adv_shares: dict[str, float] | None = None,
              red_team: RedTeamStatus | None | object = _UNSET) -> Decision:
        """red_team: the latest verified review for the ticket's thesis (None = no review). When omitted,
        the legacy ticket.red_team_done flag is used (backtests: systematic tickets below review size)."""
        L, nav = self.limits, pf.nav
        state = drawdown_state(pf, L)
        after = pf.after(ticket)
        reduces = abs(after.mv(ticket.symbol)) < abs(pf.mv(ticket.symbol))
        why: list[str] = []

        if nav <= 0:
            return Decision(False, ["non-positive NAV"], state)
        if self.kill.engaged and not reduces:
            why.append("kill switch engaged")
        if state is DDState.HALT and not reduces:
            why.append("hard drawdown stop: only risk-reducing tickets allowed")

        if not reduces:
            if not ticket.thesis_id:
                why.append("no thesis_id: every new risk needs a written thesis")
            if abs(after.mv(ticket.symbol)) / nav > L.max_single_name_pct:
                why.append(f"single-name limit {L.max_single_name_pct:.0%} NAV exceeded")
            gross_cap = L.max_gross_pct * (L.soft_gross_multiplier if state is DDState.REDUCE else 1.0)
            if after.gross / nav > gross_cap:
                why.append(f"gross limit {gross_cap:.0%} NAV exceeded")
            if abs(after.net) / nav > L.max_net_pct_abs:
                why.append(f"net limit ±{L.max_net_pct_abs:.0%} NAV exceeded")
            reviewed = ticket.red_team_done if red_team is _UNSET else red_team is not None
            if ticket.notional / nav > L.red_team_required_above_pct and not reviewed:
                why.append("red-team review required at this size")
            if isinstance(red_team, RedTeamStatus) and red_team.verdict == "reject" and not red_team.overridden:
                why.append("red team verdict is reject: log a PM override with a written reason to proceed")
            if pf.day_start_nav > 0 and (nav / pf.day_start_nav - 1) < -L.max_daily_loss_pct:
                why.append("daily loss limit hit: no new risk today")
            adv = (adv_shares or {}).get(ticket.symbol)
            if adv and ticket.qty / adv > L.max_adv_participation:
                why.append("ticket exceeds ADV participation limit")

        return Decision(approved=not why, reasons=why, dd_state=state)
