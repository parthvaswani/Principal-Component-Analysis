"""Parallax local research UI. Run with `parallax ui`.

Read-only with respect to markets: no broker connection, no order buttons. It can check tickets
against the risk engine, export them for manual entry, run research studies (each run is logged
to the hypothesis registry), and engage (not release) the kill switch.
"""
from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from parallax.backtest.holdout import HoldoutGuard
from parallax.backtest.registry import HypothesisRegistry
from parallax.core.event_log import JsonlEventLog
from parallax.core.events import EventType
from parallax.pm.book import load_book
from parallax.pm.tickets import propose_ticket, to_csv, to_text
from parallax.risk.drawdown import drawdown_state
from parallax.risk.engine import RiskEngine
from parallax.risk.killswitch import KillSwitch
from parallax.risk.limits import Limits
from parallax.risk.types import TradeTicket

ROOT = Path(__file__).resolve().parents[3]
CONFIG = ROOT / "config"
STATE = Path(os.environ.get("PARALLAX_STATE_DIR", ROOT / "state"))

limits = Limits.from_yaml(CONFIG / "risk_limits.yaml")
kill = KillSwitch(STATE / "KILL")
registry = HypothesisRegistry(STATE / "hypotheses.jsonl")
events = JsonlEventLog(STATE / "events.jsonl")
book_path = STATE / "book.yaml" if (STATE / "book.yaml").exists() else CONFIG / "book.example.yaml"
book = load_book(book_path)
guard = HoldoutGuard.from_yaml(CONFIG / "holdout.yaml", registry)

st.set_page_config(page_title="Parallax", layout="wide")
st.title("Parallax")
st.markdown("**Research only. Parallax never places orders: you place every trade yourself, by hand.**")
if kill.engaged:
    st.error(f"KILL SWITCH ENGAGED: {kill.reason}. New-risk tickets are rejected. "
             "Release with `parallax release` in a terminal.")

tab_book, tab_ticket, tab_curve, tab_hyp, tab_status = st.tabs(
    ["Book & risk", "Ticket check", "Treasury curve PCA", "Hypothesis log", "Status"])

# ---------------------------------------------------------------- book & risk
with tab_book:
    nav = book.nav
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("NAV", f"${nav:,.0f}")
    c2.metric("Gross / NAV", f"{book.gross / nav:.0%}" if nav > 0 else "n/a")
    c3.metric("Net / NAV", f"{book.net / nav:+.0%}" if nav > 0 else "n/a")
    c4.metric("Drawdown state", drawdown_state(book, limits).value)
    st.caption(f"Book file: `{book_path.relative_to(ROOT) if book_path.is_relative_to(ROOT) else book_path}` "
               "(edit by hand from your broker statement)")
    if book.positions:
        st.dataframe(pd.DataFrame([{"symbol": s, "shares": q, "price": book.prices.get(s, 0.0),
                                    "mv": book.mv(s), "% NAV": book.mv(s) / nav if nav else 0.0}
                                   for s, q in book.positions.items()]), hide_index=True)
    else:
        st.info("No positions in the book file.")
    st.subheader("Limits (config/risk_limits.yaml)")
    st.dataframe(pd.DataFrame([{"limit": k, "value": v} for k, v in vars(limits).items()]), hide_index=True)
    st.subheader("Kill switch")
    if not kill.engaged:
        reason = st.text_input("Reason", key="kill_reason")
        if st.button("Engage kill switch", type="primary", disabled=not reason.strip()):
            kill.engage(reason.strip())
            st.rerun()
    else:
        st.write("Engaged. Releasing is a deliberate act: run `parallax release` in a terminal.")

# ---------------------------------------------------------------- ticket check
with tab_ticket:
    st.write("Checks a ticket against the deterministic risk engine and logs the verdict. "
             "Nothing is sent anywhere.")
    with st.form("ticket"):
        a, b, c, d = st.columns(4)
        symbol = a.text_input("Symbol", "MBLY")
        side = b.selectbox("Side", ["buy", "sell"])
        qty = c.number_input("Shares", min_value=1.0, value=50.0, step=1.0)
        price = d.number_input("Ref price", min_value=0.01, value=12.40, step=0.01)
        thesis_id = st.text_input("Thesis id (required for new risk)")
        red_team = st.checkbox("Red-team review done")
        rationale = st.text_area("Rationale")
        submitted = st.form_submit_button("Check ticket")
    if submitted:
        t = TradeTicket(symbol.strip().upper(), side, float(qty), float(price), thesis_id=thesis_id or None,
                        red_team_done=red_team, rationale=rationale, as_of=datetime.now(UTC))
        dec = propose_ticket(t, RiskEngine(limits, kill), book, events)
        (st.success if dec.approved else st.error)(
            "Within limits" if dec.approved else "Rejected: " + "; ".join(dec.reasons))
        st.code(to_text(t), language=None)
        st.download_button("Download ticket CSV", to_csv([t]), file_name=f"ticket_{t.symbol}.csv")
    recent = events.replay(types=[EventType.TICKET_PROPOSED])[-10:]
    if recent:
        st.subheader("Recent tickets")
        st.dataframe(pd.DataFrame([{"time": e.known_time, **{k: e.payload["ticket"][k] for k in
                                    ("symbol", "side", "qty", "ref_price")},
                                    "approved": e.payload["approved"], "reasons": "; ".join(e.payload["reasons"])}
                                   for e in reversed(recent)]), hide_index=True)

# ---------------------------------------------------------------- curve PCA
with tab_curve:
    st.warning("Research output, not a trade. On smoothed public curves (Treasury par / FRED CMT) the "
               "residuals are mostly interpolation noise. The synthetic demo mean-reverts by construction.")
    up = st.file_uploader("Yield-curve CSV (date column, then one column per tenor). Leave empty for synthetic.",
                          type="csv")
    a, b, c, d = st.columns(4)
    window = a.number_input("PCA window", 60, 1000, 250)
    k = b.number_input("Components k", 1, 5, 3)
    lookback = c.number_input("Residual lookback", 5, 120, 20)
    thr = d.number_input("z threshold", 0.5, 5.0, 2.0, 0.1)
    if st.button("Run study (logged as a hypothesis trial)"):
        from parallax.fixed_income.pca_curve import (
            cumulative_residual,
            half_life,
            load_curve_csv,
            rich_cheap,
            rolling_residuals,
            zscore,
        )
        if up is not None:
            tmp = STATE / "_upload.csv"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(up.getvalue())
            dates, tenors, y = load_curve_csv(tmp)
            dataset = up.name
        else:
            from parallax.fixed_income.synthetic import TENORS_YEARS, make_curve
            y, tenors, dataset = make_curve(), [f"{t:g}y" for t in TENORS_YEARS], "synthetic"
            dates = list(range(len(y)))
        rec = registry.register("curve_pca", {"window": int(window), "k": int(k), "lookback": int(lookback),
                                              "threshold": float(thr)}, dataset=dataset)
        cres = cumulative_residual(rolling_residuals(y, int(window), int(k)), int(lookback))
        z = zscore(cres, int(window))
        st.session_state["curve"] = dict(tenors=tenors, z=z, dates=dates, rec=rec,
                                         hl=[half_life(cres[:, j]) for j in range(len(tenors))],
                                         flags=rich_cheap(z[-1], tenors, float(thr)))
    res = st.session_state.get("curve")
    if res:
        st.caption(f"Trial #{res['rec']['id']} in the registry "
                   f"({registry.trials('curve_pca')} curve_pca trials so far).")
        st.dataframe(pd.DataFrame({"tenor": res["tenors"], "latest z": res["z"][-1],
                                   "half-life (obs)": res["hl"]}), hide_index=True)
        st.write("Flags: " + (", ".join(f"{t}: {v}" for t, v in res["flags"].items()) or "none above threshold"))
        zdf = pd.DataFrame(res["z"], columns=res["tenors"], index=res["dates"]).dropna(how="all")
        st.line_chart(zdf)
        st.caption("A half-life under ~1 observation looks like bid/ask noise, not a dislocation.")

# ---------------------------------------------------------------- hypothesis log
with tab_hyp:
    ok = registry.verify()
    (st.success if ok else st.error)("Hash chain intact" if ok else "Hash chain BROKEN: the log was edited")
    st.write(f"Locked holdout starts **{guard.start}**. "
             + ("**Burned**: it has been unlocked at least once." if guard.burned else "Never unlocked."))
    rows = registry.rows()
    if rows:
        st.dataframe(pd.DataFrame([{"id": r["id"], "time": r["ts"], "name": r["name"], "dataset": r["dataset"],
                                    "params": str(r["params"]), "note": r["note"]} for r in reversed(rows)]),
                     hide_index=True)
    else:
        st.info("No hypotheses logged yet.")

# ---------------------------------------------------------------- status
with tab_status:
    st.markdown("""
| Area | Status |
|---|---|
| Tickets + risk engine + kill switch | working, tested |
| Hypothesis registry + locked holdout | working, tested |
| Treasury curve PCA | working on synthetic / uploaded CSV |
| Data ingestion (Treasury, FRED, EDGAR, prices) | Phase 2 |
| Equity PCA-regression RV (AV + cybersecurity) | Phase 3 |
| Backtester | Phase 4 |
| DV01 / duration / convexity / KRDs / butterflies | Phase 5 |
| Bachelier / Black, implied vs realized vol | Phase 6 |
| Analyst agent + news | Phase 7 |
| Red team + quant researcher | Phase 8 |
| Morning brief, journal, ticket queue | Phase 9 |
""")
    st.caption("Free data limits: see docs/DATA_LIMITS.md. Fixed-income tickets are research-only at this size.")

