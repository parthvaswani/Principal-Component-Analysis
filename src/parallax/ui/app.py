"""Parallax local research UI. Run with `parallax ui`.

Read-only with respect to markets: no broker connection, no order buttons. It can check tickets
against the risk engine, export them for manual entry, run research studies (each run is logged
to the hypothesis registry), and engage (not release) the kill switch.
"""
from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import streamlit as st

from parallax.backtest.holdout import HoldoutGuard
from parallax.backtest.registry import HypothesisRegistry
from parallax.core.event_log import JsonlEventLog
from parallax.core.events import EventType
from parallax.data.series_store import SeriesStore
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
DATA = Path(os.environ.get("PARALLAX_DATA_DIR", ROOT / "data_cache"))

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

(tab_brief, tab_queue, tab_book, tab_research, tab_quant, tab_journal, tab_ticket, tab_rv, tab_bt, tab_fi,
 tab_vol, tab_data, tab_curve, tab_hyp, tab_status) = st.tabs(
    ["Brief", "Queue", "Book & risk", "Research", "Quant lab", "Journal", "Ticket check", "Equity RV", "Backtest",
     "Fixed income", "Vol", "Data", "Treasury curve PCA", "Hypothesis log", "Status"])

from parallax.data import universe as _u9  # noqa: E402
from parallax.pm.setup import setup_status  # noqa: E402

env9 = setup_status(CONFIG)

# ---------------------------------------------------------------- morning brief (Phase 9)
with tab_brief:
    from parallax.data.docstore import DocStore as _DS9
    from parallax.pm.morning_brief import BriefContext, build

    brief_text, _ = build(BriefContext(store=SeriesStore(DATA), docs=_DS9(DATA), log=events, book=book,
                                       limits=limits, kill=kill, now=datetime.now(UTC), state_dir=STATE,
                                       basket=_u9.live_book(), env=env9, config_dir=CONFIG, data_root=DATA))
    st.markdown(brief_text)
    st.download_button("Download brief (.md)", brief_text, file_name=f"brief_{datetime.now(UTC):%Y-%m-%d}.md")

# ---------------------------------------------------------------- ticket queue (Phase 9)
with tab_queue:
    from parallax.pm.queue import TicketQueue

    tq = TicketQueue(STATE / "queue.jsonl", events, RiskEngine(limits, kill))
    st.write("Drafts come from verified theses (entries) and expired thesis horizons (exits); every draft is "
             "risk-checked. Systematic signals are watch-only. You place every trade yourself.")
    if st.button("Build drafts"):
        n9 = tq.build(SeriesStore(DATA), book, datetime.now(UTC), 0.025)
        st.success(f"{len(n9)} new draft(s)")
    items = tq.all()
    if items:
        st.dataframe(pd.DataFrame([{"id": d["id"], "status": d["status"], "kind": d["kind"],
                                    "ticket": f"{d['ticket']['side']} {d['ticket']['qty']:g} {d['ticket']['symbol']}"
                                              f" @ {d['ticket']['ref_price']:.2f}",
                                    "risk": "ok" if d["risk"]["approved"] else "; ".join(d["risk"]["reasons"]),
                                    "note": d["note"]} for d in reversed(items)]), hide_index=True)
        drafted = [d["id"] for d in items if d["status"] == "drafted"]
        if drafted:
            with st.form("q_decide"):
                qd = st.selectbox("Draft", drafted)
                why9 = st.text_input("Your reason (written before the outcome)")
                c9a, c9b = st.columns(2)
                acc, dis = c9a.form_submit_button("Accept"), c9b.form_submit_button("Dismiss")
            if acc or dis:
                try:
                    (tq.accept if acc else tq.dismiss)(qd, why9)
                    st.rerun()
                except (ValueError, PermissionError) as e:
                    st.error(str(e))
        ready = [d["id"] for d in items if d["status"] in ("accepted", "exported")]
        if ready:
            st.download_button("Export accepted tickets (CSV for manual entry)", tq.export(ready),
                               file_name="tickets.csv")
            with st.form("q_placed"):
                qp = st.selectbox("Mark as placed by you", ready)
                p1, p2 = st.columns(2)
                fpx = p1.number_input("Fill price", min_value=0.01, value=1.0)
                fq = p2.number_input("Quantity", min_value=0.0, value=1.0)
                if st.form_submit_button("Record placement"):
                    tq.mark_placed(qp, fpx, fq)
                    st.success("Recorded. Update your book in the Book & risk tab.")
    else:
        st.info("Queue is empty.")

# ---------------------------------------------------------------- decision journal (Phase 9)
with tab_journal:
    from parallax.pm.journal import outcome_review

    st.write("Every accept, dismiss, override and placement, with the reason you wrote at the time. Outcome columns "
             "are EX-POST (they use later prices) and are for learning only.")
    rev9 = outcome_review(events, SeriesStore(DATA), datetime.now(UTC))
    if rev9.height:
        st.dataframe(rev9.to_pandas(), hide_index=True)
        ov = rev9.filter(pl.col("action") == "override_red_team")
        if ov.height:
            st.caption(f"Red-team overrides: {ov.height}; average direction-adjusted 21-session return "
                       f"{ov['EXPOST_dir_ret_21d'].drop_nulls().mean() or 0:.2%} (ex-post)")
    else:
        st.info("No decisions logged yet.")

# ---------------------------------------------------------------- quant lab (Phase 8)
with tab_quant:
    import yaml as _y8

    from parallax.research.quant import QuantLab, past_results

    qcfg = _y8.safe_load((CONFIG / "research.yaml").read_text())
    qq = qcfg["quant"]

    class _LazyClaude:                      # the paid client is only built when the PM asks for proposals
        model, family = qq["model"], "anthropic"

        def complete_json(self, *a):
            from parallax.research.llm import AnthropicClient
            return AnthropicClient(qq["model"], qq["effort"]).complete_json(*a)

    from parallax.research.llm import SpendGuard as _SG
    qlab = QuantLab(STATE / "quant.jsonl", _LazyClaude(), events,
                    _SG(STATE / "llm_spend.jsonl", qcfg["spend_guard"]["max_calls_per_day"],
                        qcfg["spend_guard"]["max_usd_per_day"]),
                    holdout_start=guard.start, batch_cap=qq["batch_cap"], monthly_cap=qq["monthly_cap"])
    past8 = past_results(STATE / "backtests.jsonl", STATE / "hypotheses.jsonl")
    n_bt = len({r["params_sha256"] for r in registry.rows() if r["name"] == "pca_rv_backtest"})
    st.write(f"The quant researcher proposes variants from a fixed menu; you approve; deterministic code runs "
             f"them. Distinct backtest variants tried so far: **{n_bt}** (each one raises the deflated-Sharpe bar). "
             f"Caps: {qq['batch_cap']} per batch, {qq['monthly_cap']} runs per month. No holdout access.")
    okq = st.checkbox("I understand 'Propose' calls the Anthropic API on my account.", key="q_ok")
    if st.button("Propose (paid)", disabled=not okq):
        try:
            past_rows = [{"trial": r["trial_id"], **{k: r["params"].get(k) for k in ("basket", "window", "entry")},
                          **{k: r["metrics"].get(k) for k in ("sharpe", "dsr")}} for r in past8[-30:]]
            qlab.propose(f"Past backtest trials (pre-holdout only): {past_rows}")
        except Exception as e:  # shown to the PM (e.g. missing API key)
            st.error(f"{type(e).__name__}: {e}")
    props = qlab.all()
    if props:
        st.dataframe(pd.DataFrame([{"id": p_["id"], "status": p_["status"],
                                    "kind": (p_["params"] or {}).get("kind"),
                                    "rationale": (p_["params"] or {}).get("rationale", ""),
                                    "note": p_["reason"], "result": p_["result"]} for p_ in reversed(props)]),
                     hide_index=True)
        pend = [p_["id"] for p_ in props if p_["status"] == "proposed"]
        appr = [p_["id"] for p_ in props if p_["status"] == "approved"]
        if pend:
            q1, q2, q3 = st.columns(3)
            pid = q1.selectbox("Awaiting approval", pend)
            if q2.button("Approve"):
                qlab.approve(pid)
                st.rerun()
            dr = q3.text_input("Decline reason")
            if q3.button("Decline"):
                try:
                    qlab.decline(pid, dr)
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))
        if appr:
            rid = st.selectbox("Approved, ready to run", appr)
            if st.button("Run (deterministic, logged trial)"):
                from parallax.research.quant_runner import make_runner
                try:
                    st.write(qlab.run(rid, make_runner(DATA, STATE, CONFIG)))
                except Exception as e:  # cap reached, holdout, missing data: shown
                    st.error(f"{type(e).__name__}: {e}")
    else:
        st.info("No proposals yet.")

# ---------------------------------------------------------------- research agents (Phase 7)
with tab_research:
    import yaml as _y7

    from parallax.data import universe as _u7
    from parallax.data.docstore import DocStore

    rcfg = _y7.safe_load((CONFIG / "research.yaml").read_text())
    st.write("The analyst agent argues from filings known at the as-of date; deterministic code verifies every "
             "citation and number; you decide. Headlines are leads, never evidence.")
    a7, b7 = st.columns(2)
    tk7 = a7.selectbox("Ticker", sorted(set(_u7.live_book()) | set(_u7.basket("cybersecurity"))), key="r_tk")
    d7 = b7.date_input("As of", value=datetime.now(UTC).date(), key="r_asof")
    ts7 = datetime(d7.year, d7.month, d7.day, 23, 59, tzinfo=UTC)
    docs7 = DocStore(DATA).as_of(tk7, ts7)
    filings7 = [d for d in docs7 if d.kind != "headline"]
    heads7 = [d for d in docs7 if d.kind == "headline"]
    if filings7:
        st.dataframe(pd.DataFrame([{"doc_id": d.doc_id, "kind": d.kind, "section": d.section,
                                    "known (UTC)": d.known_time, "chars": len(d.body)} for d in filings7]),
                     hide_index=True)
    else:
        st.info(f"No filings for {tk7} known at {d7}. Run `parallax fetch filings {tk7}` "
                "(needs SEC_USER_AGENT in your shell).")
    if heads7:
        with st.expander(f"{len(heads7)} headlines (GDELT, leads only)"):
            st.dataframe(pd.DataFrame([{"seen": d.known_time, "headline": d.title, "url": d.url}
                                       for d in reversed(heads7[-50:])]), hide_index=True)
    if filings7:
        chars = min(rcfg["analyst"]["budget_chars"], sum(len(d.body) for d in filings7))
        est = chars / 4 * 4e-6 * 1.25 + 4000 * 20e-6
        st.caption(f"Model {rcfg['analyst']['model']} (effort {rcfg['analyst']['effort']}). Estimated cost per call "
                   f"≈ ${est:.2f}; daily caps: {rcfg['spend_guard']['max_calls_per_day']} calls / "
                   f"${rcfg['spend_guard']['max_usd_per_day']:.2f}.")
        if d7 < datetime.now(UTC).date():
            st.warning("Past as-of date: documents are point-in-time, but the model's training data may include "
                       "later events. Do not backtest on historical theses.")
        ok7 = st.checkbox(f"I understand this calls the Anthropic API on my account (≈ ${est:.2f}).", key="r_ok")
        c7a, c7b = st.columns(2)
        run_thesis = c7a.button("Write thesis", disabled=not ok7)
        run_prof = c7b.button("Service profile", disabled=not ok7 or tk7 not in _u7.basket("cybersecurity"))
        if run_thesis or run_prof:
            from parallax.research.analyst import AnalystAgent
            from parallax.research.facts import equity_facts
            from parallax.research.llm import AnthropicClient, SpendGuard, SpendLimit
            try:
                an = rcfg["analyst"]
                agent7 = AnalystAgent(AnthropicClient(an["model"], an["effort"], an["refusal_fallback"],
                                                      an["max_tokens"]), events,
                                      SpendGuard(STATE / "llm_spend.jsonl", rcfg["spend_guard"]["max_calls_per_day"],
                                                 rcfg["spend_guard"]["max_usd_per_day"]))
                if run_thesis:
                    facts7 = equity_facts(SeriesStore(DATA), tk7, ts7, CONFIG)
                    st.session_state["r_res"] = (tk7, agent7.write_thesis(tk7, docs7, ts7, facts7,
                                                                          an["budget_chars"]), facts7)
                else:
                    st.session_state["r_res"] = (tk7, agent7.service_profile(tk7, docs7, ts7), {})
            except SpendLimit as e:
                st.error(str(e))
            except Exception as e:  # shown to the PM (e.g. missing API key), not swallowed
                st.error(f"{type(e).__name__}: {e}")
    got7 = st.session_state.get("r_res")
    if got7 and got7[0] == tk7:
        _, res7, facts7 = got7
        (st.success if res7.status == "ok" else st.warning)(f"Status: {res7.status} · cost ${res7.cost_usd:.3f}"
                                                             + (f" · thesis id {res7.thesis_id}" if res7.thesis_id
                                                                else ""))
        for r_ in res7.reasons:
            st.write(f"- {r_}")
        if res7.thesis:
            th = res7.thesis
            st.markdown(f"**{th.direction.upper()} {th.ticker}** · horizon {th.horizon_days}d\n\n{th.summary}\n\n"
                        f"**Variant view:** {th.variant_view}")
            st.write("Catalysts:", th.catalysts)
            st.write("Kill criteria:", th.kill_criteria)
            for c_ in th.citations:
                st.caption(f"[{c_.doc_id}] “{c_.passage}”")
        if res7.profile:
            st.json(res7.profile.model_dump())
        if facts7:
            with st.expander("Deterministic facts given to the agent"):
                st.json(facts7)
    st.subheader("Red team (local Ollama model, different family from the analyst)")
    th_events = [e for e in events.replay(types=[EventType.THESIS_WRITTEN]) if e.payload.get("ticker") == tk7]
    if not th_events:
        st.caption("No verified thesis for this ticker yet.")
    else:
        tid7 = st.selectbox("Thesis", [e.payload["thesis_id"] for e in reversed(th_events)], key="rt_tid")
        if st.button("Run red team (free, local)"):
            from parallax.pm.book import load_book as _lb
            from parallax.research.crowding import crowding_stats
            from parallax.research.llm import OllamaClient
            from parallax.research.red_team import RedTeamAgent
            ev7 = next(e for e in th_events if e.payload["thesis_id"] == tid7)
            at7 = datetime.fromisoformat(ev7.payload["as_of"])
            bk7 = _u7.basket_names("cybersecurity" if tk7 in _u7.basket("cybersecurity") else "live")
            try:
                crowd7 = crowding_stats(SeriesStore(DATA), tk7, _lb(book_path), at7, bk7)
                rt7 = rcfg["red_team"]
                rta = RedTeamAgent(OllamaClient(rt7["model"], rt7["host"], rt7["num_ctx"]), events, None,
                                   analyst_family=rcfg["analyst"]["family"])
                st.session_state["rt_res"] = (tid7, rta.review(tid7, DocStore(DATA).as_of(tk7, at7), at7,
                                                               ev7.payload.get("facts", {}), crowd7), crowd7)
            except Exception as e:  # e.g. Ollama not installed / not running: shown, not swallowed
                st.error(f"{type(e).__name__}: {e}")
        rtr = st.session_state.get("rt_res")
        if rtr and rtr[0] == tid7:
            _, rres, crowd7 = rtr
            st.write(f"Status **{rres.status}** · verdict **{rres.verdict}**")
            st.dataframe(pd.DataFrame([{"kind": p_["kind"], "status": p_["status"], "point": p_["text"]}
                                       for p_ in rres.points]), hide_index=True)
            st.caption("Crowding (deterministic): " + ", ".join(
                f"{k}={v:.2f}" for k, v in crowd7.items() if isinstance(v, float)))
        from parallax.pm.tickets import red_team_status as _rts
        cur = _rts(events, tid7)
        if cur is not None and cur.verdict == "reject" and not cur.overridden:
            with st.form("override"):
                why = st.text_area("Override the red team's reject: your written reason (permanent record)")
                if st.form_submit_button("Log override"):
                    from parallax.pm.journal import override_red_team
                    try:
                        override_red_team(events, tid7, tk7, why)
                        st.success("Override recorded.")
                    except ValueError as e:
                        st.error(str(e))

# ---------------------------------------------------------------- vol (Phase 6, research only)
with tab_vol:
    import yaml as _y6

    from parallax.data.sources.options import read_snapshots
    from parallax.vol.compare import VOL_CAVEATS, _rate_fn, vol_compare
    from parallax.vol.implied import implied_vol_detail
    from parallax.vol.manual import ManualVolError, add_manual_vol, manual_vols
    from parallax.vol.pricing import bachelier, bachelier_greeks, black76, black76_greeks
    from parallax.vol.surface import FILTERS_DEFAULT, build_surface, constant_maturity_atm

    vcfg = _y6.safe_load((CONFIG / "signals.yaml").read_text())["vol"]
    st.warning("Research only. Option snapshot history starts 2026-11-28, so implied-vs-realized needs months "
               "of daily snapshots before it means anything.")
    st.subheader("Pricer")
    a, b, c, d, e, f = st.columns(6)
    vm = a.selectbox("Model", ["black", "bachelier"])
    vF = b.number_input("Forward", value=90.0 if vm == "black" else 4.00, format="%.4f")
    vK = c.number_input("Strike", value=90.0 if vm == "black" else 4.00, format="%.4f")
    vs = d.number_input("Vol (Black: decimal; Bachelier: same units as F)", value=0.15 if vm == "black" else 0.90,
                        format="%.4f")
    vT = e.number_input("Years", value=0.25, min_value=0.001, format="%.3f")
    vk = f.selectbox("Type", ["call", "put"])
    if vs > 0 and (vm == "bachelier" or (vF > 0 and vK > 0)):
        pr = (black76 if vm == "black" else bachelier)(vF, vK, vs, vT, 1.0, vk)
        g = (black76_greeks if vm == "black" else bachelier_greeks)(vF, vK, vs, vT, 1.0, vk)
        cols = st.columns(5)
        for col, (lab, val) in zip(cols, [("Price", pr), *g.items()], strict=True):
            col.metric(lab.capitalize(), f"{val:.5f}")
        px_in = st.number_input("Implied vol from a price", value=float(pr), format="%.5f")
        iv, why = implied_vol_detail(px_in, vF, vK, vT, 1.0, vk, vm)
        st.write(f"Implied vol: **{iv:.6f}**" if iv == iv else f"Implied vol: not defined ({why})")
    for tk in ("TLT", "IEF"):
        snaps = read_snapshots(DATA, tk, datetime.now(UTC))
        if snaps.is_empty():
            continue
        ts = snaps["known_time"].max()
        rate, _ = _rate_fn(SeriesStore(DATA), ts)
        if rate is None:
            st.info("No Treasury curve stored: run `parallax fetch treasury`.")
            break
        surf = build_surface(snaps.filter(pl.col("known_time") == ts), ts, rate,
                             {**FILTERS_DEFAULT, **vcfg["quote_filters"]}, vcfg["parity_strikes"])
        st.subheader(f"{tk} smile, snapshot {ts:%Y-%m-%d %H:%M} UTC · 30d ATM "
                     f"{constant_maturity_atm(surf, vcfg['cm_days']):.2%}")
        if surf.quotes.height:
            sm = surf.quotes.filter(pl.col("iv").is_not_nan()).with_columns(pl.col("expiry").cast(pl.Utf8))
            st.scatter_chart(sm.to_pandas(), x="k", y="iv", color="expiry")
        cmp_ = vol_compare(SeriesStore(DATA), DATA, tk, vcfg)
        if cmp_.height:
            st.dataframe(cmp_.to_pandas(), hide_index=True)
    st.subheader("Hand-entered implied vols (public sources only)")
    with st.form("manual_vol"):
        m1, m2, m3 = st.columns(3)
        inst = m1.text_input("Instrument", "swaption 1y10y")
        mv = m2.number_input("Normal vol (bp/yr)", value=90.0, min_value=0.0)
        od = m3.date_input("Quote date", value=datetime.now(UTC).date())
        src = st.text_input("Source (required: a public article or page you can cite)")
        if st.form_submit_button("Record vol"):
            try:
                add_manual_vol(SeriesStore(DATA), inst, mv, od, src)
                st.success("Recorded, known from now (cannot be backdated).")
            except ManualVolError as err:
                st.error(str(err))
    mvs = manual_vols(SeriesStore(DATA), datetime.now(UTC))
    if mvs.height:
        st.dataframe(mvs.select("instrument", "obs_date", "value", "known_time", "source").to_pandas(),
                     hide_index=True)
    for cv6 in VOL_CAVEATS:
        st.caption("• " + cv6)

# ---------------------------------------------------------------- fixed income (Phase 5, research only)
with tab_fi:
    import json as _json

    import yaml as _yaml

    from parallax.fixed_income import bonds as FB
    from parallax.fixed_income.butterfly import FI_CAVEATS, fly_history, rolldown_bp, tenor_years
    from parallax.fixed_income.curve import build_curve, key_rate_durations
    from parallax.fixed_income.data import latest_curve, par_wide

    st.warning("Research only: fixed-income ideas are never executable at this account size.")
    fic = _yaml.safe_load((CONFIG / "signals.yaml").read_text())["fixed_income"]
    fw = par_wide(SeriesStore(DATA), datetime.now(UTC), fic["tenors"])
    st.subheader("Bond calculator")
    a, b, c, d, e = st.columns(5)
    cpn = a.number_input("Coupon %", 0.0, 20.0, 4.25, 0.125)
    mat = b.date_input("Maturity", value=datetime(2034, 11, 15).date())
    yv = c.number_input("Yield %", -1.0, 30.0, 4.30, 0.01)
    stl = d.date_input("Settle", value=FB.settlement_date(datetime.now(UTC).date()))
    conv = e.selectbox("Convention", ["treasury", "street"])
    try:
        bd = FB.Bond(cpn / 100, mat, FB.add_months(mat, -120))
        y0 = yv / 100
        cl = FB.price_from_yield(bd, y0, stl, conv)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Clean", f"{cl:.4f}")
        m2.metric("Accrued", f"{FB.accrued(bd, stl):.4f}")
        m3.metric("Mod. duration", f"{FB.modified_duration(bd, y0, stl, conv):.3f}")
        m4.metric("DV01 / $1mm", f"${FB.dv01(bd, y0, stl, conv) * 1e4:,.0f}")
        m5.metric("Convexity", f"{FB.convexity(bd, y0, stl, conv):.1f}")
        if fw.height:
            cd, ten, par = latest_curve(fw)
            krd = key_rate_durations(bd, stl, build_curve(ten, par))
            st.caption(f"Key-rate durations on the {cd} par curve (sum = effective duration)")
            st.bar_chart(pd.DataFrame({"key tenor (y)": [str(k) for k in krd], "KRD": list(krd.values())}),
                         x="key tenor (y)", y="KRD")
    except ValueError as err:
        st.error(str(err))
    if fw.height:
        cd, ten, par = latest_curve(fw)
        cv = build_curve(ten, par)
        tt = np.linspace(0.5, 30, 60)
        st.subheader(f"Curve on {cd}: par, zero, 6m forward")
        st.line_chart(pd.DataFrame({"years": tt, "par %": cv.par_at(tt) * 100,
                                    "zero %": [cv.zero(x) * 100 for x in tt],
                                    "6m forward %": [cv.forward(x, x + 0.5) * 100 for x in tt]}), x="years")
        st.subheader("Butterflies")
        curve_pts = {tenor_years(k): v for k, v in fw.drop_nulls().tail(1).to_dicts()[0].items() if k != "obs_date"}
        rows = []
        for legs in fic["flies"]:
            hist = fly_history(fw, tuple(legs), fic["fly_z_window"], fic["pca_window"]).drop_nulls()
            if not hist.height:
                continue
            r = hist.tail(1).to_dicts()[0]
            rd = [rolldown_bp(curve_pts, tenor_years(lab), fic["rolldown_months"] / 12) for lab in legs]
            rows.append({"fly": "/".join(legs), "date": r["obs_date"], "level bp": r["fly_bp"], "z": r["z"],
                         "PCA wings": f"{r['w_short_pca']:+.2f} / {r['w_long_pca']:+.2f}",
                         "roll-down 50/50 bp": -0.5 * rd[0] + rd[1] - 0.5 * rd[2]})
            st.line_chart(hist.select("obs_date", "fly_bp").tail(750).to_pandas(), x="obs_date", y="fly_bp")
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    else:
        st.info("No Treasury curve stored yet: run `parallax fetch treasury`.")
    oos_path = STATE / "curve_oos.jsonl"
    st.subheader("Curve-PCA residual: out-of-sample reversion test")
    if oos_path.exists():
        res = [_json.loads(x) for x in oos_path.read_text().splitlines() if x.strip()]
        st.dataframe(pd.DataFrame([{"trial": r["trial_id"], "window": r["params"]["window"],
                                    "pooled IC": r["pooled"]["reversion_ic"], "pooled t": r["pooled"]["t_stat"],
                                    "period": f"{r['params']['start']} to {r['params']['end']}"} for r in res]),
                     hide_index=True)
        st.caption("Pooled t ignores cross-tenor correlation (divide by roughly 3 for 9 related tenors).")
    else:
        st.caption("Not run yet. It is a logged, pre-registered test: `parallax curve-oos` in a terminal.")
    for cv_ in FI_CAVEATS:
        st.caption("• " + cv_)

# ---------------------------------------------------------------- backtest (Phase 4)
with tab_bt:
    from parallax.backtest.costs import CostModel
    from parallax.backtest.engine import BTParams, run_backtest
    from parallax.data import universe as _u
    from parallax.signals.pca_rv import RVParams as _RVP

    st.write("Replays the PCA-RV signal with the frozen parameters, realistic costs and the same risk engine. "
             "Every run is logged as a hypothesis trial and counted in the deflated Sharpe.")
    a, b, c = st.columns(3)
    bt_basket = a.selectbox("Basket ", ["live", "cybersecurity"], key="bt_basket")
    bt_scale = b.selectbox("Scale", ["small", "large"], key="bt_scale",
                           format_func=lambda x: "$15k, whole shares" if x == "small" else "$1M, fractional")
    btp = BTParams.from_yaml(CONFIG / "signals.yaml", bt_scale)
    bt_end = c.date_input("Last day (before holdout)", value=min(btp.end, guard.start - timedelta(days=1)),
                          max_value=guard.start - timedelta(days=1), key="bt_end")
    if st.button("Run backtest"):
        try:
            res = run_backtest(SeriesStore(DATA), _u.basket_names(bt_basket), end=bt_end,
                               rv=_RVP.from_yaml(CONFIG / "signals.yaml"), bt=btp,
                               costs=CostModel.from_yaml(CONFIG / "costs.yaml"), limits=limits, guard=guard,
                               registry=registry, results_path=STATE / "backtests.jsonl",
                               basket=f"{bt_basket}|{bt_scale}")
            st.session_state["bt"] = res
        except Exception as e:  # shown to the PM, not swallowed
            st.error(f"{type(e).__name__}: {e}")
    res = st.session_state.get("bt")
    if res:
        m = res.metrics
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Sharpe", f"{m['sharpe']:.2f}")
        k2.metric("Deflated Sharpe", f"{m['dsr']:.2f}", help=f"{m['n_trials']} variants tried so far")
        k3.metric("Max drawdown", f"{m['max_drawdown']:.1%}")
        k4.metric("Ann. return", f"{m['ann_return']:.1%}")
        k5.metric("Cost drag / yr", f"{m['cost_drag_ann']:.1%}")
        st.line_chart(res.daily.select("date", "nav").to_pandas(), x="date", y="nav")
        st.dataframe(pd.DataFrame([{"metric": k, "value": v} for k, v in m.items()]), hide_index=True)
        if res.trades.height:
            with st.expander(f"{res.trades.height} simulated fills"):
                st.dataframe(res.trades.to_pandas(), hide_index=True)
        if res.rejections:
            with st.expander(f"{len(res.rejections)} risk-engine rejections"):
                st.dataframe(pd.DataFrame(res.rejections), hide_index=True)
        for cv in res.caveats:
            st.caption("• " + cv)
    st.caption("Holdout evaluation is CLI-only and one-shot: `parallax holdout-eval --reason ... "
               "--i-understand-this-burns-the-holdout`.")

# ---------------------------------------------------------------- equity RV (Phase 3)
with tab_rv:
    from dataclasses import replace as _replace

    from parallax.data import universe
    from parallax.signals.fundamentals import InsufficientPeers
    from parallax.signals.pca_rv import RVParams
    from parallax.signals.run import VALUATION_CAVEATS, run_rv, run_valuation

    frozen = RVParams.from_yaml(CONFIG / "signals.yaml")
    bk_label = st.selectbox("Basket", ["Physical AI / AV (live book)", "Cybersecurity (research)"])
    bk = "live" if bk_label.startswith("Physical") else "cybersecurity"
    mode = st.radio("Mode", ["Live: latest data, frozen params", "Research: past date, any params (logged)"],
                    horizontal=True)
    research = mode.startswith("Research")
    params = frozen
    as_of_ts = datetime.now(UTC)
    if research:
        a, b, c, d = st.columns(4)
        rdate = a.date_input("As of (before holdout)", value=guard.start - timedelta(days=1),
                             max_value=guard.start - timedelta(days=1))
        params = _replace(frozen, window=int(b.number_input("Window", 60, 750, frozen.window)),
                          k=int(c.number_input("k", 1, 5, frozen.k)),
                          entry=float(d.number_input("Entry |s|", 0.5, 3.0, frozen.entry, 0.05)))
        as_of_ts = datetime(rdate.year, rdate.month, rdate.day, 23, 59, tzinfo=UTC)
        st.caption("Each research run is logged as a hypothesis trial.")
    else:
        st.caption(f"Frozen params (config/signals.yaml): {frozen}")
    if st.button("Compute relative value"):
        try:
            res = run_rv(SeriesStore(DATA), universe.basket_names(bk), as_of_ts, params,
                         mode="research" if research else "live", guard=guard, registry=registry,
                         frozen=frozen, log=events, basket=bk)
            st.session_state["rv"] = (bk, res)
        except Exception as e:  # shown to the PM, not swallowed
            st.error(f"{type(e).__name__}: {e}")
    got = st.session_state.get("rv")
    if got and got[0] == bk:
        res = got[1]
        grp = universe.groups(bk)
        st.write(f"**{res.mode.upper()}** · signal date **{res.signal_date}** · window "
                 f"{res.window_start} → {res.window_end}")
        st.dataframe(res.table.with_columns(
            pl.col("ticker").replace_strict(grp, default="").alias("group")).sort("s_score", nulls_last=True)
            .to_pandas(), hide_index=True)
        for cv in res.caveats:
            st.caption("• " + cv)
    if bk == "cybersecurity":
        st.subheader("Peer valuation (SEC XBRL)")
        if st.button("Compute peer valuation"):
            try:
                vt = run_valuation(SeriesStore(DATA), universe.basket_names(bk), datetime.now(UTC))
                svc = universe.groups(bk)
                st.dataframe(vt.with_columns(pl.col("ticker").replace_strict(svc, default="").alias("service"))
                             .sort("loo_premium", nulls_last=True).to_pandas(), hide_index=True)
            except InsufficientPeers as e:
                st.warning(f"{e}. Run `parallax fetch edgar` with SEC_USER_AGENT set.")
        for cv in VALUATION_CAVEATS:
            st.caption("• " + cv)
        st.caption("• 'Service' is a fixed tag from config/universe.yaml. Cited explanations from 10-K text "
                   "and news come in Phase 7.")


# ---------------------------------------------------------------- data
with tab_data:
    from parallax.data.status import data_status
    st.write(f"Point-in-time store at `{DATA}`. Fetch with `parallax fetch treasury|fred|edgar|prices|options` "
             "in a terminal (the UI never downloads anything).")
    rows = data_status(DATA)
    st.dataframe(pd.DataFrame([{"dataset": r["dataset"], "rows": r["rows"], "series": r["series"],
                                "last obs": r["last_obs"], "last known (UTC)": r["last_known"],
                                "known when": r["known_rule"], "caveats": " / ".join(r["caveats"])}
                               for r in rows]), hide_index=True)
    curve_now = SeriesStore(DATA).wide("treasury_par", datetime.now(UTC))
    if curve_now.height:
        from parallax.data.sources.treasury import tenor_years
        last = curve_now.tail(1).to_dicts()[0]
        pts = sorted((tenor_years(k), k.removeprefix("UST_PAR_"), v) for k, v in last.items()
                     if k != "obs_date" and v is not None)
        st.subheader(f"Treasury par curve, {last['obs_date']}")
        st.line_chart(pd.DataFrame({"maturity (years)": [p[0] for p in pts], "par yield %": [p[2] for p in pts]}),
                      x="maturity (years)", y="par yield %")
        st.caption("Smoothed fitted curve published by Treasury.")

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
    st.subheader("Update your book (from your broker statement)")
    with st.form("book_edit"):
        cash9 = st.number_input("Cash", value=float(book.cash))
        cur_pos = "\n".join(f"{s_} {q_:g} {book.prices.get(s_, 0.0):g}" for s_, q_ in book.positions.items())
        pos_text = st.text_area("Positions: one per line as TICKER SHARES PRICE (shares negative for shorts)",
                                cur_pos)
        h1, h2 = st.columns(2)
        hwm9 = h1.number_input("High-water mark", value=float(book.high_water_mark))
        dsn9 = h2.number_input("NAV at start of day", value=float(book.day_start_nav))
        if st.form_submit_button("Save book"):
            from parallax.pm.book import update_book
            from parallax.risk.types import Portfolio as _P
            try:
                pos9, px9 = {}, {}
                for ln in pos_text.splitlines():
                    if ln.strip():
                        tk_, q_, p_ = ln.split()
                        pos9[tk_.upper()], px9[tk_.upper()] = float(q_), float(p_)
                d9 = update_book(STATE / "book.yaml", _P(cash=cash9, positions=pos9, prices=px9,
                                                         high_water_mark=hwm9, day_start_nav=dsn9), events)
                st.success(f"Saved. Changes: {d9 or 'none'}")
            except ValueError as e:
                st.error(f"Could not save: {e} (format: TICKER SHARES PRICE)")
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
        rationale = st.text_area("Rationale")
        submitted = st.form_submit_button("Check ticket")
    if submitted:
        t = TradeTicket(symbol.strip().upper(), side, float(qty), float(price), thesis_id=thesis_id or None,
                        rationale=rationale, as_of=datetime.now(UTC))
        from parallax.pm.tickets import red_team_status
        rts = red_team_status(events, t.thesis_id)
        st.caption("Red team (from the event log): " + ("no verified review" if rts is None else
                   f"{rts.verdict}" + (" · overridden by PM" if rts.overridden else "")))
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
    src_choice = st.radio("Data", ["Synthetic demo", "Stored Treasury par curve", "Upload CSV"], horizontal=True)
    up = st.file_uploader("Yield-curve CSV (date column, then one column per tenor)", type="csv") \
        if src_choice == "Upload CSV" else None
    if src_choice != "Synthetic demo":
        st.caption(f"Real data is truncated before the locked holdout ({guard.start}).")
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
        y = None
        if src_choice == "Upload CSV" and up is not None:
            tmp = STATE / "_upload.csv"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_bytes(up.getvalue())
            dates, tenors, y = load_curve_csv(tmp)
            dataset = up.name
        elif src_choice == "Stored Treasury par curve":
            cols = [f"UST_PAR_{t}" for t in ("3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y")]
            w = SeriesStore(DATA).wide("treasury_par", datetime.now(UTC))
            w = w.select(["obs_date", *[c for c in cols if c in w.columns]]).drop_nulls()
            if w.height:
                dates, tenors = w["obs_date"].to_list(), [c.removeprefix("UST_PAR_") for c in w.columns[1:]]
                y, dataset = w.drop("obs_date").to_numpy(), "treasury_par (stored, as of now)"
        elif src_choice == "Synthetic demo":
            from parallax.fixed_income.synthetic import TENORS_YEARS, make_curve
            y, tenors, dataset = make_curve(), [f"{t:g}y" for t in TENORS_YEARS], "synthetic"
            dates = list(range(len(y)))
        if y is not None and src_choice != "Synthetic demo":
            cut = guard.cutoff_index(dates)
            dates, y = dates[:cut], y[:cut]
            dataset += f" [< {guard.start}]"
        if y is None or len(y) < int(window) + int(lookback) + 30:
            st.error("No usable data: fetch with `parallax fetch treasury`, upload a CSV, or shorten the window.")
            st.stop()
        rec = registry.register("curve_pca", {"window": int(window), "k": int(k), "lookback": int(lookback),
                                              "threshold": float(thr)}, dataset=dataset)
        resid = rolling_residuals(y, int(window), int(k))
        cres = cumulative_residual(resid, int(lookback))
        z = zscore(cres, int(window))
        full = np.cumsum(np.nan_to_num(resid), axis=0)[int(window) + 1:]   # full running sum, not rolling
        st.session_state["curve"] = dict(tenors=tenors, z=z, dates=dates, rec=rec,
                                         hl=[half_life(full[:, j]) for j in range(len(tenors))],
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
    st.subheader("Setup checklist")
    for k_, lab_ in {"SEC_USER_AGENT": "SEC_USER_AGENT set in your shell (filings)",
                     "ANTHROPIC_API_KEY": "Anthropic API key (analyst, quant researcher)",
                     "ollama": "Ollama running locally (red team)",
                     "daily_job": "Daily data job installed"}.items():
        st.write(("✅ " if env9[k_] else "⬜ ") + lab_)
    st.markdown("""
| Area | Status |
|---|---|
| Tickets + risk engine + kill switch | working, tested |
| Hypothesis registry + locked holdout | working, tested |
| Treasury curve PCA | working on synthetic / uploaded CSV |
| PIT data: Treasury, FRED, EDGAR/XBRL, prices, option snapshots | working (Phase 2) |
| Equity PCA-regression RV + cyber peer valuation | working (Phase 3) |
| Backtester (costs, risk engine, deflated Sharpe, holdout-eval) | working (Phase 4) |
| Bond maths, curve, KRDs, butterflies, curve-PCA OOS test | working (Phase 5, research only) |
| Bachelier / Black, implied vs realized vol | working (Phase 6, research only) |
| Analyst agent (cited theses, service profiles) + filings/headlines | working (Phase 7) |
| Red team (local Ollama) + quant researcher (menu, approvals, caps) | working (Phase 8) |
| Morning brief, ticket queue, book editor, decision journal | working (Phase 9) |
""")
    st.caption("Free data limits: see docs/DATA_LIMITS.md. Fixed-income tickets are research-only at this size.")

