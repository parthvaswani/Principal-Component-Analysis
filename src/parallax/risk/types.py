from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Literal

Side = Literal["buy", "sell"]

DEFAULT_CAVEATS: tuple[str, ...] = (
    "Research output, not an order. You place every trade yourself, at your broker, by hand.",
    "Numbers come from deterministic code on point-in-time data; check the as-of time before acting.",
)


@dataclass(frozen=True)
class TradeTicket:
    """A proposed trade for the PM to review. Plain data: it cannot send itself anywhere."""

    symbol: str
    side: Side
    qty: float
    ref_price: float
    thesis_id: str | None = None
    red_team_done: bool = False
    rationale: str = ""
    as_of: datetime | None = None          # time of the newest data the ticket relies on
    caveats: tuple[str, ...] = DEFAULT_CAVEATS

    def __post_init__(self) -> None:
        if not self.symbol.strip():
            raise ValueError("symbol required")
        if self.side not in ("buy", "sell"):
            raise ValueError("side must be 'buy' or 'sell'")
        if not self.qty > 0:
            raise ValueError("qty must be positive (direction comes from side)")
        if not self.ref_price > 0:
            raise ValueError("ref_price must be positive")
        if not self.caveats or not all(c.strip() for c in self.caveats):
            raise ValueError("a ticket must carry caveats")
        if self.as_of is not None and self.as_of.tzinfo is None:
            raise ValueError("as_of must be timezone-aware")

    @property
    def signed_qty(self) -> float:
        return self.qty if self.side == "buy" else -self.qty

    @property
    def notional(self) -> float:
        return self.qty * self.ref_price


@dataclass(frozen=True)
class RedTeamStatus:
    """Latest VERIFIED red-team review for a ticket's thesis, passed to the risk engine as data."""

    verdict: Literal["proceed", "reduce_size", "reject"]
    overridden: bool = False          # PM logged an override with a written reason


@dataclass
class Portfolio:
    """The PM's book as entered by the PM (read from a file, never from a broker API)."""

    cash: float
    positions: dict[str, float] = field(default_factory=dict)
    prices: dict[str, float] = field(default_factory=dict)
    high_water_mark: float = 0.0
    day_start_nav: float = 0.0

    def mv(self, symbol: str) -> float:
        return self.positions.get(symbol, 0.0) * self.prices.get(symbol, 0.0)

    @property
    def nav(self) -> float:
        return self.cash + sum(self.mv(s) for s in self.positions)

    @property
    def gross(self) -> float:
        return sum(abs(self.mv(s)) for s in self.positions)

    @property
    def net(self) -> float:
        return sum(self.mv(s) for s in self.positions)

    def after(self, ticket: TradeTicket) -> Portfolio:
        """Hypothetical book if the ticket were filled at ref_price. Does not mutate self."""
        pos = dict(self.positions)
        pos[ticket.symbol] = pos.get(ticket.symbol, 0.0) + ticket.signed_qty
        prices = {**self.prices, ticket.symbol: self.prices.get(ticket.symbol, ticket.ref_price)}
        return replace(self, cash=self.cash - ticket.signed_qty * ticket.ref_price,
                       positions=pos, prices=prices)
