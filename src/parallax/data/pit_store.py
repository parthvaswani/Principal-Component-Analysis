"""Point-in-time document store. Always query by known_time, never by period_end."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class Doc:
    doc_id: str
    ticker: str
    kind: str                # 10-K | 10-Q | 8-K | transcript | news
    known_time: datetime     # when we could first have seen it
    body: str
    section: str = ""        # business | risk_factors | mdna | press_release | headline ...
    title: str = ""
    url: str = ""


class PITStore:
    def __init__(self) -> None:
        self._docs: list[Doc] = []

    def add(self, doc: Doc) -> None:
        self._docs.append(doc)

    def as_of(self, ticker: str, ts: datetime) -> list[Doc]:
        """Everything about `ticker` knowable at `ts`. The only way research code reads docs."""
        return sorted((d for d in self._docs if d.ticker == ticker and d.known_time <= ts),
                      key=lambda d: d.known_time)
