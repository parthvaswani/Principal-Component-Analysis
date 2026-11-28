"""Ticker lists from config/universe.yaml."""
from __future__ import annotations

from pathlib import Path

import yaml

UNIVERSE = Path(__file__).resolve().parents[3] / "config" / "universe.yaml"


def _load(path: Path = UNIVERSE) -> dict:
    return yaml.safe_load(path.read_text())


def _flatten(d) -> list[str]:
    if isinstance(d, list):
        return [str(x).upper() for x in d]
    return [t for v in d.values() for t in _flatten(v)]


def live_book(path: Path = UNIVERSE) -> list[str]:
    return _flatten(_load(path)["sectors"])


def basket(name: str, path: Path = UNIVERSE, include_verify: bool = False) -> list[str]:
    b = dict(_load(path)["research_baskets"][name])
    if not include_verify:
        b.pop("verify", None)
    return _flatten(b)


def rates(path: Path = UNIVERSE) -> dict:
    return _load(path)["rates"]
