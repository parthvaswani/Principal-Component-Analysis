"""Guardrail: Parallax proposes tickets; the PM places every trade by hand.

These tests fail if anyone reintroduces order placement or broker write access.
"""
import ast
import importlib.util
import re
from pathlib import Path

SRC = Path(__file__).parents[1] / "src" / "parallax"

BROKER_LIBS = {
    "ib_insync", "ib_async", "ibapi", "alpaca", "alpaca_trade_api", "robin_stocks", "tda",
    "schwab", "tastytrade", "ccxt", "etrade", "webull", "questrade", "oandapyV20", "fxcmpy",
}
FORBIDDEN_NAMES = re.compile(
    r"\b(submit_order|place_order|placeOrder|send_order|OrderManager|PaperBroker|class \w*Broker)\b"
)


def _py_files():
    return sorted(SRC.rglob("*.py"))


def test_execution_package_is_gone():
    assert importlib.util.find_spec("parallax.execution") is None
    assert not (SRC / "execution").exists()


def test_no_broker_libraries_imported():
    for f in _py_files():
        for node in ast.walk(ast.parse(f.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            for n in names:
                assert n.split(".")[0] not in BROKER_LIBS, f"{f}: imports broker lib {n}"


def test_no_order_placement_code():
    for f in _py_files():
        hits = FORBIDDEN_NAMES.findall(f.read_text())
        assert not hits, f"{f}: order-placement identifiers {hits}"


def test_ticket_has_no_way_to_send_itself():
    from parallax.risk.types import TradeTicket
    for verb in ("submit", "place", "send", "execute", "transmit", "route"):
        assert not any(verb in a.lower() for a in dir(TradeTicket) if not a.startswith("__")), verb
