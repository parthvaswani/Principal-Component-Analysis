"""Point-in-time passage selection: BM25 over paragraph chunks of documents known at as_of."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime

from parallax.data.pit_store import Doc

_TOK = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Passage:
    doc_id: str
    kind: str
    section: str
    known_time: datetime
    text: str


def _chunks(text: str, size: int = 1500) -> list[str]:
    out, cur = [], ""
    for para in text.split("\n"):
        if cur and len(cur) + len(para) + 1 > size:
            out.append(cur)
            cur = ""
        cur = f"{cur}\n{para}" if cur else para
        while len(cur) > size:
            out.append(cur[:size])
            cur = cur[size:]
    if cur:
        out.append(cur)
    return out


def select_passages(docs: list[Doc], query: str, as_of: datetime, budget_chars: int = 120_000,
                    k1: float = 1.5, b: float = 0.75) -> list[Passage]:
    visible = sorted((d for d in docs if d.known_time <= as_of and d.kind != "headline"),
                     key=lambda d: (d.known_time, d.doc_id))
    chunks = [(d, i, c) for d in visible for i, c in enumerate(_chunks(d.body))]
    if not chunks:
        return []
    toks = [_TOK.findall(c.lower()) for _, _, c in chunks]
    avg = sum(map(len, toks)) / len(toks)
    df = Counter(t for ts in toks for t in set(ts))
    q = _TOK.findall(query.lower())
    n = len(chunks)
    scored = []
    for (d, i, c), ts in zip(chunks, toks, strict=True):
        tf = Counter(ts)
        s = sum(math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) * tf[t] * (k1 + 1)
                / (tf[t] + k1 * (1 - b + b * len(ts) / avg)) for t in q if tf[t])
        if s > 0:
            scored.append((-s, d.doc_id, i, d, c))
    out, used = [], 0
    for _, _, _, d, c in sorted(scored, key=lambda x: x[:3]):
        if used + len(c) > budget_chars:
            continue
        out.append(Passage(d.doc_id, d.kind, d.section, d.known_time, c))
        used += len(c)
    return out
