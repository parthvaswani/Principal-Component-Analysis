"""Pre-trade risk checks. Agents propose; this module disposes.

No LLM calls and no network in this package. Keep it that way.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from parallax.execution.killswitch import KillSwitch

from .drawdown import DDState, drawdown_state
from .limits import Limits
from .types import Order, Portfolio


@dataclass
class Decision:
    approved: bool
    reasons: list[str] = field(default_factory=list)
    dd_state: DDState = DDState.NORMAL


class RiskEngine:
    def __init__(self, limits: Limits, kill: KillSwitch) -> None:
        self.limits = limits
        self.kill = kill

    def check(self, order: Order, pf: Portfolio,
              adv_shares: dict[str, float] | None = None) -> Decision:
        L, nav = self.limits, pf.nav
        state = drawdown_state(pf, L)
        after = pf.after(order)
        reduces = abs(after.mv(order.symbol)) < abs(pf.mv(order.symbol))
        why: list[str] = []

        if nav <= 0:
            return Decision(False, ["non-positive NAV"], state)
        if self.kill.engaged and not reduces:
            why.append("kill switch engaged")
        if state is DDState.HALT and not reduces:
            why.append("hard drawdown stop: only risk-reducing orders allowed")

        if not reduces:
            if not order.thesis_id:
                why.append("no thesis_id: every new risk needs a written thesis")
            if abs(after.mv(order.symbol)) / nav > L.max_single_name_pct:
                why.append(f"single-name limit {L.max_single_name_pct:.0%} NAV exceeded")
            gross_cap = L.max_gross_pct * (L.soft_gross_multiplier if state is DDState.REDUCE else 1.0)
            if after.gross / nav > gross_cap:
                why.append(f"gross limit {gross_cap:.0%} NAV exceeded")
            if abs(after.net) / nav > L.max_net_pct_abs:
                why.append(f"net limit ±{L.max_net_pct_abs:.0%} NAV exceeded")
            if order.notional / nav > L.red_team_required_above_pct and not order.red_team_done:
                why.append("red-team review required at this size")
            if pf.day_start_nav > 0 and (nav / pf.day_start_nav - 1) < -L.max_daily_loss_pct:
                why.append("daily loss limit hit: no new risk today")
            if adv_shares and order.symbol in adv_shares:
                if order.qty / adv_shares[order.symbol] > L.max_adv_participation:
                    why.append("order exceeds ADV participation limit")

        return Decision(approved=not why, reasons=why, dd_state=state)
