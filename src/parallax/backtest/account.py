"""Simulated account for backtests. Applies simulated fills to an in-memory ledger; it has no
connection to any broker and cannot reach one.
"""
from __future__ import annotations

from .costs import CostModel


class SimAccount:
    def __init__(self, cash: float, costs: CostModel, fractional: bool) -> None:
        self.cash = float(cash)
        self.costs = costs
        self.fractional = fractional
        self.positions: dict[str, float] = {}
        self.totals = {"commission": 0.0, "spread": 0.0, "borrow": 0.0, "dividends": 0.0}

    def fill(self, name: str, shares: float, price: float, half_spread: float) -> tuple[float, float]:
        """Simulated fill of `shares` (signed) around `price`. Returns (fill_price, commission)."""
        if shares == 0:
            return price, 0.0
        if not self.fractional and float(shares) != int(shares):
            raise ValueError("whole shares only in this account")
        side = 1.0 if shares > 0 else -1.0
        px = price * (1 + side * half_spread)
        comm = self.costs.commission(shares, price)
        self.cash -= shares * px + comm
        self.totals["commission"] += comm
        self.totals["spread"] += abs(shares) * price * half_spread
        new = self.positions.get(name, 0.0) + shares
        if abs(new) < 1e-12:
            self.positions.pop(name, None)
        else:
            self.positions[name] = new
        return px, comm

    def apply_actions(self, splits: dict[str, float], dividends: dict[str, float]) -> None:
        """Ex-date events: splits rescale share counts; longs receive and shorts pay dividends."""
        for n, r in splits.items():
            if n in self.positions:
                self.positions[n] *= r
        for n, d in dividends.items():
            if n in self.positions:
                amt = self.positions[n] * d
                self.cash += amt
                self.totals["dividends"] += amt

    def accrue_borrow(self, prices: dict[str, float]) -> None:
        for n, q in self.positions.items():
            if q < 0 and n in prices:
                fee = -q * prices[n] * self.costs.borrow_rate(n) / 252
                self.cash -= fee
                self.totals["borrow"] += fee

    def market_value(self, prices: dict[str, float]) -> float:
        return sum(q * prices[n] for n, q in self.positions.items())

    def gross(self, prices: dict[str, float]) -> float:
        return sum(abs(q * prices[n]) for n, q in self.positions.items())

    def nav(self, prices: dict[str, float]) -> float:
        return self.cash + self.market_value(prices)
