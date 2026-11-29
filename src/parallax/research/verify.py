"""Deterministic checks on agent output. Agents never produce numbers; these enforce it.

verify_citations: each citation must quote a document that (a) was passed to the agent, (b) was known
  at the as-of time, (c) is not a news headline, and (d) contains the passage verbatim (whitespace,
  quotes and dashes normalised).
verify_numbers: every number in the prose must be supported by a cited passage or by the
  deterministic facts, with honest rounding (a claim may round its source, not exceed it).
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from parallax.data.pit_store import Doc

_TRANS = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-",
                        "−": "-", " ": " "})


def normalise(s: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", s).translate(_TRANS).split())


def _get(c, k):
    return c[k] if isinstance(c, dict) else getattr(c, k)


def verify_citations(citations: Iterable, docs: list[Doc], as_of: datetime) -> list[str]:
    by_id = {d.doc_id: d for d in docs}
    errs = []
    for c in citations:
        did, passage = _get(c, "doc_id"), _get(c, "passage")
        d = by_id.get(did)
        if d is None:
            errs.append(f"{did}: unknown document (not provided to the agent)")
        elif d.kind == "headline":
            errs.append(f"{did}: news headlines are leads, not citable evidence")
        elif d.known_time > as_of:
            errs.append(f"{did}: filed {d.known_time:%Y-%m-%d %H:%M}Z, after the as-of time")
        elif len(normalise(passage)) < 10:
            errs.append(f"{did}: passage too short to verify")
        elif normalise(passage) not in normalise(d.body):
            errs.append(f"{did}: passage not found verbatim: {passage[:60]!r}")
    return errs


_SCALE = {"%": 1.0, "bp": 1.0, "bps": 1.0, "x": 1.0, "k": 1e3, "thousand": 1e3, "m": 1e6, "mn": 1e6, "mm": 1e6,
          "million": 1e6, "b": 1e9, "bn": 1e9, "billion": 1e9, "": 1.0}
_NUM = re.compile(
    r"(?<![\w.$])(?P<sign>[-+])?(?P<dollar>\$)?(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?P<dec>\.\d+)?"
    r"(?:\s?(?P<unit>%|bps|bp|billion|million|thousand|bn|mn|mm|b|m|k|x)\b|(?P<pct>%))?"
    r"(?!-[A-Za-z])(?![\w%])")


@dataclass(frozen=True)
class Number:
    raw: str
    value: float       # as written, in its own unit (31 for "31%", 1.2 for "$1.2bn")
    decimals: int
    unit: str
    base: float        # in base units (1.2e9 for "$1.2bn"; percent and bp stay as written)


def extract_numbers(text: str) -> list[Number]:
    out = []
    for m in _NUM.finditer(normalise(text)):
        unit = (m.group("unit") or m.group("pct") or "").lower()
        digits = m.group("num").replace(",", "")
        dec = m.group("dec") or ""
        v = float(digits + dec) * (-1 if m.group("sign") == "-" else 1)
        plain_int = not unit and not dec and not m.group("dollar")
        if plain_int and (abs(v) <= 12 or 1900 <= v <= 2099):          # counts, item numbers, years
            continue
        out.append(Number(m.group(0).strip(), v, len(dec) - 1 if dec else 0, unit, v * _SCALE.get(unit, 1.0)
                          if unit not in ("%", "bp", "bps", "x") else v))
    return out


def _round(x: float, d: int) -> float:
    q = 10 ** d
    return math.floor(abs(x) * q + 0.5) / q * (1 if x >= 0 else -1)


def _supports(claim: Number, candidates: list[float]) -> bool:
    scale = _SCALE.get(claim.unit, 1.0) if claim.unit not in ("%", "bp", "bps", "x") else 1.0
    return any(abs(_round(c / scale, claim.decimals) - claim.value) < 1e-9 for c in candidates)


def verify_numbers(text: str, citations: Iterable, docs: list[Doc], facts: dict) -> list[str]:
    by_id = {d.doc_id: d for d in docs}
    cands: list[float] = []
    for c in citations:
        d = by_id.get(_get(c, "doc_id"))
        if d is not None and d.kind != "headline":
            cands += [n.base for n in extract_numbers(d.body)]
    for v in facts.values():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            cands += [float(v), float(v) * 100]
    return [f"unsupported number {n.raw!r}: not in any cited passage or deterministic fact"
            for n in extract_numbers(text) if not _supports(n, cands)]
