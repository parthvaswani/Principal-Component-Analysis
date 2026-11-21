from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

Side = Literal["buy", "sell"]


@dataclass(frozen=True)
class Order:
    symbol: str
    side: Side
    qty: float
    ref_price: float
    thesis_id: str | None = None
    red_team_done: bool = False

    @property
    def signed_qty(self) -> float:
        return self.qty if self.side == "buy" else -self.qty

    @property
    def notional(self) -> float:
        return self.qty * self.ref_price


@dataclass
class Portfolio:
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

    def after(self, order: Order) -> "Portfolio":
        pos = dict(self.positions)
        pos[order.symbol] = pos.get(order.symbol, 0.0) + order.signed_qty
        prices = {**self.prices, order.symbol: self.prices.get(order.symbol, order.ref_price)}
        return replace(self, cash=self.cash - order.signed_qty * order.ref_price,
                       positions=pos, prices=prices)
