"""Ticker lists from config/universe.yaml."""
from __future__ import annotations

from pathlib import Path

import yaml

UNIVERSE = Path(__file__).resolve().parents[3] / "config" / "universe.yaml"


def _load(path: Path = UNIVERSE) -> dict:
    return yaml.safe_load(path.read_text())


def _flatten(d) -> list[str]:
    if isinstance(d, list):
        bad = [x for x in d if not isinstance(x, str)]
        if bad:
            raise ValueError(f"non-string tickers in universe.yaml {bad}: quote them (YAML reads ON as true)")
        return [x.upper() for x in d]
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


def groups(name: str = "live", path: Path = UNIVERSE) -> dict[str, str]:
    """ticker -> sub-sector / service group, for the live book ('live') or a research basket."""
    u = _load(path)
    src = u["sectors"] if name == "live" else u["research_baskets"][name]
    return {t: g for g, ts in src.items() if g != "verify" for t in _flatten(ts)}


def basket_names(name: str, path: Path = UNIVERSE) -> list[str]:
    return live_book(path) if name == "live" else basket(name, path)
