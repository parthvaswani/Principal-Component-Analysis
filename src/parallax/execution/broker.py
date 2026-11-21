from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from parallax.risk.types import Order


@dataclass(frozen=True)
class Fill:
    symbol: str
    qty: float          # signed
    price: float


class Broker(Protocol):
    def submit(self, order: Order) -> Fill | None: ...
    def positions(self) -> dict[str, float]: ...   # used for reconciliation


class PaperBroker:
    """Fills at ref_price. Replace with a slippage/borrow-aware model before trusting P&L."""

    def __init__(self) -> None:
        self._pos: dict[str, float] = {}

    def submit(self, order: Order) -> Fill:
        self._pos[order.symbol] = self._pos.get(order.symbol, 0.0) + order.signed_qty
        return Fill(order.symbol, order.signed_qty, order.ref_price)

    def positions(self) -> dict[str, float]:
        return dict(self._pos)
