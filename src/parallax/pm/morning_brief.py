"""Morning brief: one page, deterministic (no LLM), built from the event log and data stores.

1. Book: NAV, gross/net, drawdown state, kill switch, day P&L split factor vs idiosyncratic (approx.)
2. Thesis monitor: horizon countdown, kill criteria, red-team status, new filings since the thesis,
   ESTIMATED next earnings (from 8-K cadence: there is no free earnings calendar)
3. Idea pipeline: recent theses + verdicts, queue, watch-only systematic signals, quant approvals
4. Rates & vol (research only)
5. System health: data freshness, audit-log integrity, holdout, LLM spend, setup checklist
Every value depends only on the context passed in (including `now`), so the same inputs give the
same brief.
"""
from __future__ import annotations

import json
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

from parallax.core.event_log import EventLog
from parallax.core.events import EventType
from parallax.data.docstore import DocStore
from parallax.data.series_store import SeriesStore
from parallax.risk.drawdown import drawdown_state
from parallax.risk.killswitch import KillSwitch
from parallax.risk.limits import Limits
from parallax.risk.types import Portfolio

from .attribution import pnl_attribution
from .tickets import red_team_status

STALE_DAYS = {"prices_yf": 4, "treasury_par": 4, "fred": 5}


@dataclass
class BriefContext:
    store: SeriesStore
    docs: DocStore
    log: EventLog
    book: Portfolio
    limits: Limits
    kill: KillSwitch
    now: datetime
    state_dir: Path
    basket: list[str]
    env: dict = field(default_factory=dict)          # setup checklist flags, gathered by the caller
    config_dir: Path = Path("config")
    data_root: Path | None = None


def _money(x: float) -> str:
    return f"${x:,.0f}"


def _book(c: BriefContext, lines: list[str], data: dict) -> None:
    b, nav = c.book, c.book.nav
    st = drawdown_state(b, c.limits).value
    data["book"] = {"nav": nav, "gross": b.gross, "net": b.net, "drawdown_state": st, "kill": c.kill.engaged}
    lines.append("## 1. Book")
    if c.kill.engaged:
        lines.append(f"**KILL SWITCH ENGAGED**: {c.kill.reason}. New-risk tickets are rejected.")
    lines.append(f"NAV {_money(nav)} · gross {b.gross / nav:.0%} · net {b.net / nav:+.0%} · drawdown state **{st}**"
                 if nav > 0 else "NAV is not positive: check state/book.yaml.")
    if b.positions:
        a = pnl_attribution(c.store, b, c.now, c.basket)
        data["book"]["attribution"] = {k: a[k] for k in ("date", "total", "factor", "idio")}
        if a["date"]:
            lines.append(f"Day P&L ({a['date']}): {_money(a['total'])} = factor {_money(a['factor'])} + "
                         f"idiosyncratic {_money(a['idio'])} (PCA approximation)")
        top = sorted(b.positions, key=lambda s: -abs(b.mv(s)))[:5]
        lines.append("Largest: " + ", ".join(f"{s} {b.mv(s) / nav:+.1%}" for s in top))
    else:
        lines.append("No positions in the book.")


def _theses(c: BriefContext) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    for e in c.log.replay(as_of=c.now, types=[EventType.THESIS_WRITTEN]):
        latest[e.payload["ticker"]] = e.payload
    return latest


def _earnings_est(c: BriefContext, ticker: str):
    prs = sorted(d.known_time for d in c.docs.as_of(ticker, c.now, kinds=["8-K"]) if d.section == "press_release")
    if len(prs) < 2:
        return None
    gap = timedelta(days=statistics.median((b - a).days for a, b in zip(prs, prs[1:], strict=False)))
    est = prs[-1] + gap
    while est < c.now:
        est += gap
    return est.date()


def _monitor(c: BriefContext, lines: list[str], data: dict) -> None:
    lines.append("## 2. Thesis monitor")
    rows = []
    for t, p in sorted(_theses(c).items()):
        th, as_of = p["thesis"], datetime.fromisoformat(p["as_of"])
        days_left = int(th["horizon_days"]) - (c.now.date() - as_of.date()).days
        rt = red_team_status(c.log, p["thesis_id"])
        new = [d.doc_id for d in c.docs.as_of(t, c.now) if d.kind != "headline" and d.known_time > as_of]
        est = _earnings_est(c, t)
        rows.append({"ticker": t, "thesis_id": p["thesis_id"], "direction": th["direction"], "days_left": days_left,
                     "red_team": None if rt is None else rt.verdict, "new_filings": new,
                     "next_earnings_est": est})
        held = c.book.positions.get(t, 0.0)
        lines.append(f"- **{t}** {th['direction']} ({'held' if held else 'not held'}) · {days_left} days left · "
                     f"red team: {('none' if rt is None else rt.verdict + (' (overridden)' if rt.overridden else ''))}"
                     f" · next earnings {'estimated ~' + str(est) + ' (from filing cadence)' if est else 'unknown'}")
        lines.append(f"  kill criteria: {'; '.join(th['kill_criteria'])}")
        if new:
            lines.append(f"  **{len(new)} new filing(s) since the thesis: evidence to review** ({', '.join(new[:4])})")
    if not rows:
        lines.append("No verified theses yet.")
    data["theses"] = rows


def _pipeline(c: BriefContext, lines: list[str], data: dict) -> None:
    lines.append("## 3. Idea pipeline")
    recent = [e for e in c.log.replay(as_of=c.now, types=[EventType.THESIS_WRITTEN])
              if e.known_time >= c.now - timedelta(days=14)]
    lines.append(f"New verified theses (14d): {len(recent)}" + (": " + ", ".join(
        f"{e.payload['ticker']} {e.payload['thesis']['direction']}" for e in recent) if recent else ""))
    q = c.state_dir / "queue.jsonl"
    if q.exists():
        from .queue import TicketQueue
        drafts = [d for d in TicketQueue(q, c.log, None).all() if d["status"] == "drafted"]
        lines.append(f"Queue: {len(drafts)} draft(s) awaiting your decision")
    qq = c.state_dir / "quant.jsonl"
    if qq.exists():
        from parallax.research.quant import QuantLab
        n = sum(1 for p in QuantLab(qq, None, c.log, None, c.now.date()).all() if p["status"] == "proposed")
        lines.append(f"Quant proposals awaiting approval: {n}")
    try:
        from parallax.backtest.holdout import HoldoutGuard
        from parallax.backtest.registry import HypothesisRegistry
        from parallax.signals.pca_rv import RVParams
        from parallax.signals.run import run_rv
        p = RVParams.from_yaml(c.config_dir / "signals.yaml")
        reg = HypothesisRegistry(Path("/dev/null"))
        tab = run_rv(c.store, c.basket, c.now, p, mode="live", guard=HoldoutGuard(c.now.date(), reg), registry=reg,
                     frozen=p).table
        flagged = tab.filter(pl.col("label").is_in(["cheap vs peers", "rich vs peers"]))
        lines.append("Systematic PCA-RV (WATCH-ONLY; backtest showed no edge after costs): " + (
            ", ".join(f"{r['ticker']} {r['label']} (s={r['s_score']:+.2f})" for r in flagged.iter_rows(named=True))
            or "nothing flagged"))
    except ValueError as e:
        lines.append(f"Systematic PCA-RV: unavailable ({e})")


def _rates(c: BriefContext, lines: list[str], data: dict) -> None:
    lines.append("## 4. Rates & vol (research only)")
    if "treasury_par" not in c.store.datasets():
        lines.append("No Treasury curve stored.")
    else:
        import yaml

        from parallax.fixed_income.butterfly import fly_history
        from parallax.fixed_income.data import par_wide
        fi = yaml.safe_load((c.config_dir / "signals.yaml").read_text())["fixed_income"]
        w = par_wide(c.store, c.now, fi["tenors"])
        for legs in fi["flies"]:
            if not all(f"UST_PAR_{lab}" in w.columns for lab in legs):
                lines.append(f"{'/'.join(legs)} fly: curve not available as of now")
                continue
            h = fly_history(w, tuple(legs), fi["fly_z_window"], fi["pca_window"]).drop_nulls()
            if h.height:
                r = h.tail(1).to_dicts()[0]
                lines.append(f"{'/'.join(legs)} fly {r['fly_bp']:+.1f}bp, z {r['z']:+.2f} ({r['obs_date']})")
    if c.data_root and (c.data_root / "options").exists():
        import yaml

        from parallax.vol.compare import vol_compare
        vc = yaml.safe_load((c.config_dir / "signals.yaml").read_text())["vol"]
        t = vol_compare(c.store, c.data_root, "TLT", vc, now=c.now)
        if t.height and "iv30" in t.columns:
            r = t.tail(1).to_dicts()[0]
            lines.append(f"TLT 30d ATM implied {r['iv30']:.1%} vs realized 20d {r['rv20']:.1%} "
                         f"(snapshot {r['date']}; history is short)")
    else:
        lines.append("No option snapshots.")


def _health(c: BriefContext, lines: list[str], data: dict) -> None:
    lines.append("## 5. System health")
    stale, fresh = [], []
    for ds, max_days in STALE_DAYS.items():
        h = c.store.history(ds)
        if h.height:
            last = h["obs_date"].max()
            age = (c.now.date() - last).days
            (stale if age > max_days else fresh).append(ds)
            lines.append(f"- {ds}: last observation {last} ({age}d){' **STALE**' if age > max_days else ''}")
    reg = c.state_dir / "hypotheses.jsonl"
    if reg.exists():
        from parallax.backtest.registry import HypothesisRegistry
        ok = HypothesisRegistry(reg).verify()
        lines.append(f"- hypothesis log hash chain: {'intact' if ok else '**BROKEN**'}")
    spend = c.state_dir / "llm_spend.jsonl"
    if spend.exists():
        rows = [json.loads(x) for x in spend.read_text().splitlines() if x.strip()]
        today = [r for r in rows if r["ts"][:10] == c.now.date().isoformat()]
        lines.append(f"- LLM calls today: {len(today)} (${sum(r['cost_usd'] for r in today):.2f})")
    labels = {"SEC_USER_AGENT": "SEC_USER_AGENT (filings)", "ANTHROPIC_API_KEY": "Anthropic API key (analyst, quant)",
              "ollama": "Ollama running (red team)", "daily_job": "daily data job installed"}
    for k, lab in labels.items():
        if k in c.env:
            lines.append(f"- setup: {lab}: {'ok' if c.env[k] else 'not set'}")
    if c.kill.engaged:
        lines.append("- kill switch: **ENGAGED**")
    data["health"] = {"stale": stale, "fresh": fresh}


def build(c: BriefContext) -> tuple[str, dict]:
    lines = [f"# Parallax morning brief, {c.now:%Y-%m-%d %H:%M} UTC",
             "_Research output. Parallax never places orders: you decide and place every trade._", ""]
    data: dict = {}
    for section in (_book, _monitor, _pipeline, _rates, _health):
        section(c, lines, data)
        lines.append("")
    out = []                       # Markdown: plain lines become paragraphs; list items stay tight
    for i, ln in enumerate(lines):
        out.append(ln)
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if ln and not (ln.startswith(("-", "  ")) and nxt.startswith(("-", "  "))):
            out.append("")
    return "\n".join(out).rstrip() + "\n", data
