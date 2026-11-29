"""SEC filing text: 10-K (Business, Risk Factors, MD&A), 10-Q (MD&A), 8-K earnings press releases
(exhibit 99.1). known_time = the filing's EDGAR acceptance time. Public domain; needs SEC_USER_AGENT.
"""
from __future__ import annotations

import json
import re
from datetime import UTC, date, datetime, timedelta
from html.parser import HTMLParser
from pathlib import Path

from .. import known_time as kt
from ..docstore import DocStore
from ..pit_store import Doc
from ..raw_cache import RawCache
from . import edgar

_BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section", "td"}
_SKIP = {"script", "style", "ix:header", "head", "title"}


class _Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in _SKIP:
            self.skip += 1
        elif tag in _BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in _SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in _BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def html_to_text(html: str) -> str:
    p = _Text()
    p.feed(html)
    lines = [re.sub(r"[ \t ]+", " ", ln).strip() for ln in "".join(p.out).splitlines()]
    return "\n".join(ln for ln in lines if ln)


_SECTIONS_10K = {
    "business": (r"^item\s*1\.?\s*business\b", r"^item\s*1a\b"),
    "risk_factors": (r"^item\s*1a\.?\s*risk\s+factors\b", r"^item\s*(1b|1c|2)\b"),
    "mdna": (r"^item\s*7\.?\s*management", r"^item\s*(7a|8)\b"),
}
_SECTIONS_10Q = {"mdna": (r"^item\s*2\.?\s*management", r"^item\s*(3|4)\b")}


def _split(text: str, spec: dict) -> dict[str, str]:
    out = {}
    for name, (start, end) in spec.items():
        best = ""
        for m in re.finditer(start, text, re.I | re.M):
            e = re.compile(end, re.I | re.M).search(text, m.end())
            chunk = text[m.start():e.start() if e else len(text)].strip()
            if len(chunk) > len(best):
                best = chunk
        out[name] = best
    return out


def split_10k_sections(text: str) -> dict[str, str]:
    """Longest match per section, so table-of-contents lines lose to the real section."""
    return _split(text, _SECTIONS_10K)


def split_10q_sections(text: str) -> dict[str, str]:
    return _split(text, _SECTIONS_10Q)


_EX991 = re.compile(r"(ex(hibit)?[-_]?99[-_.]?0?1)(?!\d)", re.I)


def exhibit_99_1(names: list[str]) -> str | None:
    for n in names:
        if n.lower().endswith((".htm", ".html", ".txt")) and _EX991.search(n):
            return n
    return None


def _url(cik: int, accession: str, name: str = "") -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{name}"


def fetch_filings(tickers: list[str], root: str | Path, cache: RawCache, store: DocStore, fetcher_factory,
                  ten_k: int = 2, ten_q: int = 4, eight_k_days: int = 365) -> dict[str, int]:
    """Latest 10-Ks/10-Qs and the last year's earnings 8-Ks (item 2.02) per ticker."""
    f = fetcher_factory(edgar.user_agent(), 0.15)
    now = datetime.now(UTC)
    ciks = edgar.parse_company_tickers(json.loads(f.get(edgar.TICKERS_URL)))
    added: dict[str, int] = {}
    for t in tickers:
        cik = ciks.get(t.upper())
        if cik is None:
            added[t] = -1
            continue
        sub = json.loads(f.get(edgar.submissions_url(cik)))
        recent = sub["filings"]["recent"]
        rows = [dict(zip(recent, vals, strict=False)) for vals in zip(*recent.values(), strict=False)]
        cutoff = date.today() - timedelta(days=eight_k_days)
        pick = ([r for r in rows if r["form"] == "10-K"][:ten_k] + [r for r in rows if r["form"] == "10-Q"][:ten_q]
                + [r for r in rows if r["form"] == "8-K" and "2.02" in (r.get("items") or "")
                   and date.fromisoformat(r["filingDate"]) >= cutoff])
        docs: list[Doc] = []
        for r in pick:
            acc, kt_ = r["accessionNumber"], kt.edgar_acceptance(r["acceptanceDateTime"])
            try:
                if r["form"] == "8-K":
                    idx = json.loads(f.get(_url(cik, acc, "index.json")))
                    name = exhibit_99_1([i["name"] for i in idx["directory"]["item"]])
                    if not name:
                        continue
                    body = f.get(_url(cik, acc, name))
                    cache.put("edgar", body, _url(cik, acc, name), "htm", now)
                    docs.append(Doc(f"sec:{acc}:press_release", t.upper(), "8-K", kt_, html_to_text(body.decode(
                        "utf-8", "replace")), "press_release", f"8-K {r['filingDate']} earnings release",
                        _url(cik, acc, name)))
                    continue
                body = f.get(_url(cik, acc, r["primaryDocument"]))
                cache.put("edgar", body, _url(cik, acc, r["primaryDocument"]), "htm", now)
                text = html_to_text(body.decode("utf-8", "replace"))
                secs = split_10k_sections(text) if r["form"] == "10-K" else split_10q_sections(text)
                for name, sec in secs.items():
                    if sec:
                        docs.append(Doc(f"sec:{acc}:{name}", t.upper(), r["form"], kt_, sec, name,
                                        f"{r['form']} {r.get('reportDate') or r['filingDate']} {name}",
                                        _url(cik, acc, r["primaryDocument"])))
            except Exception as e:  # noqa: BLE001  one bad filing must not stop the run; reported below
                docs.append(Doc(f"sec:{acc}:error", t.upper(), "error", kt_, f"fetch/parse failed: {e}"))
        added[t] = store.add([d for d in docs if d.kind != "error"])
    return added
