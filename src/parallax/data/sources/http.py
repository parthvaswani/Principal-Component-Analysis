"""The one place Parallax opens HTTP connections (read-only GETs to public data sources)."""
from __future__ import annotations

import time

import httpx

DEFAULT_UA = "parallax-research/0.2 (personal research; public data)"


class Fetcher:
    """Polite GET client: fixed timeout, minimum spacing between requests, retries on 429/5xx."""

    def __init__(self, user_agent: str = DEFAULT_UA, min_interval_s: float = 0.25, retries: int = 3,
                 transport: httpx.BaseTransport | None = None) -> None:
        self._c = httpx.Client(headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
                               timeout=30.0, follow_redirects=True, transport=transport)
        self.min_interval_s, self.retries, self._last = min_interval_s, retries, 0.0

    def get(self, url: str) -> bytes:
        for attempt in range(self.retries + 1):
            wait = self.min_interval_s - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            r = self._c.get(url)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.retries:
                # never retry faster than the site's own spacing; honour Retry-After when given
                ra = r.headers.get("retry-after", "")
                time.sleep(max(2 ** attempt, self.min_interval_s, float(ra) if ra.isdigit() else 0.0))
                continue
            r.raise_for_status()
            return r.content
        raise RuntimeError("unreachable")

    def close(self) -> None:
        self._c.close()
