"""News HEADLINES from the GDELT DOC 2.0 API (free, open; credit: The GDELT Project).

Only headline, URL, domain and first-seen time are stored. Full article text is never fetched
(publishers' copyrighted content). Headlines are leads for the PM, never citable evidence.
GDELT asks for at most one request every 5 seconds; requests are spaced 6s apart.
"""
from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from urllib.parse import quote

import httpx

from ..docstore import DocStore
from ..pit_store import Doc
from ..raw_cache import RawCache

API = "https://api.gdeltproject.org/api/v2/doc/doc"


class GdeltRateLimited(RuntimeError):
    pass


class GdeltQueryError(RuntimeError):
    """GDELT answered with a plain-text error (e.g. 'The specified phrase is too short.')."""


def url(company: str, max_records: int = 50) -> str:
    term = f'"{company}"' if " " in company.strip() else company.strip()   # GDELT rejects short quoted phrases
    q = quote(f"{term} sourcelang:english")
    return f"{API}?query={q}&mode=artlist&format=json&maxrecords={max_records}&sort=datedesc"


def parse_artlist(obj, ticker: str) -> list[Doc]:
    if isinstance(obj, (bytes, str)):
        text = obj.decode("utf-8", "replace") if isinstance(obj, bytes) else obj
        if text.lstrip().startswith("Please limit"):
            raise GdeltRateLimited(text[:120])
        if not text.strip():
            return []
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as e:
            raise GdeltQueryError(text.strip()[:200]) from e
    out = []
    for a in obj.get("articles", []) or []:
        title = " ".join((a.get("title") or "").split())
        if not title or not a.get("url"):
            continue
        seen = datetime.strptime(a["seendate"], "%Y%m%dT%H%M%SZ").replace(tzinfo=UTC)
        did = "gdelt:" + hashlib.sha1(a["url"].encode()).hexdigest()[:16]
        out.append(Doc(did, ticker, "headline", seen, title, "headline", title, a["url"]))
    return out


def fetch_headlines(names: dict[str, str], store: DocStore, cache: RawCache, fetcher) -> dict[str, int]:
    """names: ticker -> company name used in the query."""
    added = {}
    for t, company in names.items():
        u = url(company)
        try:
            body = fetcher.get(u)
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:
                added[t] = -1                          # rate limited: report and move on
                continue
            raise
        cache.put("gdelt", body, u, "json", datetime.now(UTC))
        try:
            added[t] = store.add(parse_artlist(body, t))
        except GdeltRateLimited:
            added[t] = -1
        except GdeltQueryError:
            added[t] = -2
    return added
