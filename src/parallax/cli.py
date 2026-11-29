from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import typer

from parallax.risk.killswitch import KillSwitch

app = typer.Typer(help="parallax: single-PM pod research system. Proposes tickets; you place trades.")

STATE = Path(os.environ.get("PARALLAX_STATE_DIR", "state"))
DATA = Path(os.environ.get("PARALLAX_DATA_DIR", "data_cache"))

fetch_app = typer.Typer(help="Download public data into the point-in-time store (network).")
app.add_typer(fetch_app, name="fetch")


def _book_path() -> Path:
    p = STATE / "book.yaml"
    return p if p.exists() else Path("config/book.example.yaml")


@app.command("init-db")
def init_db() -> None:
    """Apply SQL migrations (optional Postgres backend)."""
    import psycopg
    with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
        for f in sorted(Path("db/migrations").glob("*.sql")):
            conn.execute(f.read_text())
            typer.echo(f"applied {f.name}")


@app.command()
def brief(save: bool = typer.Option(True, help="also write state/briefs/YYYY-MM-DD.md")) -> None:
    """Print the deterministic morning brief."""
    from parallax.pm.morning_brief import build
    text, _ = build(_brief_ctx())
    typer.echo(text)
    if save:
        out = STATE / "briefs" / f"{datetime.now(UTC):%Y-%m-%d}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text)


@app.command()
def kill(reason: str) -> None:
    """Engage the kill switch: every new-risk ticket is rejected until released."""
    KillSwitch(STATE / "KILL").engage(reason)
    typer.echo("KILL SWITCH ENGAGED")


@app.command()
def release() -> None:
    """Release the kill switch (deliberate, manual, CLI only)."""
    KillSwitch(STATE / "KILL").release()
    typer.echo("released")


@app.command("ticket-check")
def ticket_check(symbol: str, side: str, qty: float, price: float,
                 thesis_id: str = typer.Option(None, help="thesis this ticket rests on"),
                 rationale: str = "") -> None:
    """Run a ticket through the deterministic risk engine and print it for manual entry."""
    from parallax.core.event_log import JsonlEventLog
    from parallax.pm.book import load_book
    from parallax.pm.tickets import propose_ticket, to_text
    from parallax.risk.engine import RiskEngine
    from parallax.risk.limits import Limits
    from parallax.risk.types import TradeTicket

    t = TradeTicket(symbol.upper(), side.lower(), qty, price, thesis_id=thesis_id,  # type: ignore[arg-type]
                    rationale=rationale, as_of=datetime.now(UTC))     # red-team status comes from the event log
    engine = RiskEngine(Limits.from_yaml("config/risk_limits.yaml"), KillSwitch(STATE / "KILL"))
    d = propose_ticket(t, engine, load_book(_book_path()), JsonlEventLog(STATE / "events.jsonl"))
    typer.echo(to_text(t))
    typer.echo(f"\nRISK: {'WITHIN LIMITS' if d.approved else 'REJECTED'} (drawdown state: {d.dd_state.value})")
    for r in d.reasons:
        typer.echo(f"  - {r}")


@app.command("curve-pca")
def curve_pca(csv_path: str = typer.Argument(None, help="Yield-curve CSV; omit to use synthetic demo data"),
              window: int = 250, k: int = 3, lookback: int = 20, threshold: float = 2.0) -> None:
    """Run the yield-curve PCA study and print rich/cheap flags (research output, not orders)."""
    import numpy as np

    from parallax.backtest.registry import HypothesisRegistry
    from parallax.fixed_income.pca_curve import (
        cumulative_residual,
        half_life,
        load_curve_csv,
        rich_cheap,
        rolling_residuals,
        zscore,
    )
    if csv_path:
        _, tenors, y = load_curve_csv(csv_path)
        dataset = Path(csv_path).name
    else:
        from parallax.fixed_income.synthetic import TENORS_YEARS, make_curve
        tenors, y, dataset = [f"{t:g}y" for t in TENORS_YEARS], make_curve(), "synthetic"
        typer.echo("[synthetic data: residual noise is mean-reverting BY CONSTRUCTION; "
                   "this demo checks the code, not any edge]")
    reg = HypothesisRegistry(STATE / "hypotheses.jsonl")
    reg.register("curve_pca", {"window": window, "k": k, "lookback": lookback, "threshold": threshold},
                 dataset=dataset)
    resid = rolling_residuals(y, window, k)
    c = cumulative_residual(resid, lookback)
    z = zscore(c, window)
    full = np.cumsum(np.nan_to_num(resid), axis=0)[window + 1:]   # half-life of the FULL running sum, not the
    typer.echo("half-life (obs): " + ", ".join(                    # rolling sum (which always looks reverting)
        f"{t}={half_life(full[:, j]):.1f}" for j, t in enumerate(tenors)))
    flags = rich_cheap(z[-1], tenors, threshold)
    typer.echo("flags: " + (str(flags) if flags else "none above threshold"))
    typer.echo("A half-life under ~1 day is bid/ask-like noise, not a tradeable dislocation.")
    typer.echo(f"(logged as trial #{reg.trials('curve_pca')} of curve_pca)")


@app.command()
def ui() -> None:
    """Launch the local research UI (Streamlit). Read-only: no broker, no orders."""
    import subprocess
    import sys
    app_path = Path(__file__).parent / "ui" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path),
                    "--browser.gatherUsageStats", "false"], check=False)


# ---------------------------------------------------------------- data (Phase 2)
def _stores():
    from parallax.data.raw_cache import RawCache
    from parallax.data.series_store import SeriesStore
    return RawCache(DATA), SeriesStore(DATA)


@fetch_app.command("treasury")
def fetch_treasury(start_year: int = 1990, end_year: int = typer.Option(None, help="default: this year")) -> None:
    """US Treasury daily par yield curve, one CSV per year."""
    from parallax.data.sources import treasury
    from parallax.data.sources.http import Fetcher
    cache, store = _stores()
    end = end_year or datetime.now(UTC).year
    f = Fetcher()
    try:
        n = treasury.fetch(list(range(start_year, end + 1)), cache, store, f)
    finally:
        f.close()
    typer.echo(f"treasury_par: {n} new rows")


@fetch_app.command("fred")
def fetch_fred(series: list[str] = typer.Argument(None, help="FRED ids; default from universe.yaml")) -> None:
    """FRED H.15 Treasury series (no API key)."""
    from parallax.data import universe
    from parallax.data.sources import fred
    from parallax.data.sources.http import Fetcher
    cache, store = _stores()
    f = Fetcher(min_interval_s=1.0)                    # FRED robots.txt: Crawl-delay: 1
    try:
        n = fred.fetch(series or universe.rates()["fred_series"], cache, store, f)
    finally:
        f.close()
    typer.echo(f"fred: {n} new rows")


@fetch_app.command("edgar")
def fetch_edgar(tickers: list[str] = typer.Argument(None, help="default: live book + cybersecurity basket")) -> None:
    """SEC filings index + XBRL facts. Needs SEC_USER_AGENT='Name email' in your shell."""
    from parallax.data import universe
    from parallax.data.sources import edgar
    from parallax.data.sources.http import Fetcher
    cache, store = _stores()
    tk = tickers or sorted(set(universe.live_book()) | set(universe.basket("cybersecurity")))
    try:
        res = edgar.fetch(tk, DATA, cache, store, lambda ua, gap: Fetcher(ua, gap))
    except edgar.MissingUserAgent as e:
        raise typer.Exit(str(e)) from e
    for t, n in res.items():
        typer.echo(f"{t}: " + ("not an SEC registrant / ticker not found" if n < 0 else f"{n} new fact rows"))


@fetch_app.command("prices")
def fetch_prices(tickers: list[str] = typer.Argument(None, help="default: live book + cybersecurity basket"),
                 source: str = typer.Option("yfinance", help="yfinance | stooq")) -> None:
    """Daily bars + splits/dividends. yfinance needs: pip install -e '.[data]'."""
    from parallax.data import universe
    from parallax.data.sources import prices
    cache, store = _stores()
    tk = tickers or sorted(set(universe.live_book()) | set(universe.basket("cybersecurity")))
    if source == "stooq":
        from parallax.data.sources.http import Fetcher
        f = Fetcher()
        try:
            res = prices.fetch_stooq(tk, cache, store, f)
        finally:
            f.close()
    else:
        res = prices.fetch_yf(tk, cache, store)
    for t, n in res.items():
        typer.echo(f"{t}: " + ("no data" if n < 0 else f"{n} new rows"))
    typer.echo("caveat: survivorship bias (no delisted names); personal research use only.")


@fetch_app.command("options")
def fetch_options(tickers: list[str] = typer.Argument(None, help="default: TLT IEF"),
                  expiries: int = 20) -> None:
    """Snapshot option chains now. Run once a day to build an implied-vol history."""
    from parallax.data import universe
    from parallax.data.sources import options
    res = options.snapshot(tickers or universe.rates()["option_underlyings"], DATA, expiries)
    for t, n in res.items():
        typer.echo(f"{t}: {n} contracts snapshotted")


@app.command("data-status")
def data_status_cmd() -> None:
    """Freshness and caveats for every dataset."""
    from parallax.data.status import data_status
    for r in data_status(DATA):
        typer.echo(f"{r['dataset']:<14} rows={r['rows']:<9} series={r['series']:<5} last_obs={r['last_obs']} "
                   f"last_known={r['last_known']}")
        for c in r["caveats"]:
            typer.echo(f"    - {c}")


# ---------------------------------------------------------------- signals (Phase 3)
def _rv_context():
    from parallax.backtest.holdout import HoldoutGuard
    from parallax.backtest.registry import HypothesisRegistry
    from parallax.signals.pca_rv import RVParams
    reg = HypothesisRegistry(STATE / "hypotheses.jsonl")
    return HoldoutGuard.from_yaml("config/holdout.yaml", reg), reg, RVParams.from_yaml("config/signals.yaml")


@app.command()
def rv(basket: str = typer.Option("live", help="live | cybersecurity"),
       research: bool = typer.Option(False, help="research mode: holdout-guarded, logged as a trial"),
       as_of: str = typer.Option(None, help="research mode: YYYY-MM-DD (must be before the holdout)"),
       window: int = None, k: int = None, entry: float = None) -> None:
    """PCA-regression relative value for a basket. Live mode uses the frozen params in config/signals.yaml."""
    from dataclasses import replace

    from parallax.core.event_log import JsonlEventLog
    from parallax.data import universe
    from parallax.data.series_store import SeriesStore
    from parallax.signals.run import run_rv
    guard, reg, frozen = _rv_context()
    params = replace(frozen, **{n: v for n, v in (("window", window), ("k", k), ("entry", entry)) if v is not None})
    ts = datetime.now(UTC)
    if research:
        if not as_of:
            raise typer.BadParameter("research mode needs --as-of")
        d = datetime.fromisoformat(as_of)
        ts = datetime(d.year, d.month, d.day, 23, 59, tzinfo=UTC)
    res = run_rv(SeriesStore(DATA), universe.basket_names(basket), ts, params,
                 mode="research" if research else "live", guard=guard, registry=reg, frozen=frozen,
                 log=JsonlEventLog(STATE / "events.jsonl"), basket=basket)
    typer.echo(f"{res.mode.upper()} | basket={basket} | signal date {res.signal_date} | "
               f"window {res.window_start}..{res.window_end} | {params}")
    with __import__("polars").Config(tbl_rows=60, tbl_cols=12, float_precision=2):
        typer.echo(res.table.sort("s_score", nulls_last=True))
    for c in res.caveats:
        typer.echo(f"  - {c}")


@app.command()
def valuation(basket: str = typer.Option("cybersecurity", help="research basket")) -> None:
    """Peer-relative EV/Sales vs growth and FCF margin from SEC XBRL (needs `parallax fetch edgar`)."""
    import polars as pl

    from parallax.data import universe
    from parallax.data.series_store import SeriesStore
    from parallax.signals.fundamentals import InsufficientPeers
    from parallax.signals.run import VALUATION_CAVEATS, run_valuation
    min_peers = __import__("yaml").safe_load(Path("config/signals.yaml").read_text())["valuation"]["min_peers"]
    try:
        tab = run_valuation(SeriesStore(DATA), universe.basket_names(basket), datetime.now(UTC), min_peers)
    except InsufficientPeers as e:
        raise typer.Exit(f"{e}. Run `parallax fetch edgar` (needs SEC_USER_AGENT) first.") from e
    with pl.Config(tbl_rows=60, tbl_cols=12, float_precision=2):
        typer.echo(tab.sort("loo_premium", nulls_last=True))
    for c in VALUATION_CAVEATS:
        typer.echo(f"  - {c}")


# ---------------------------------------------------------------- backtest (Phase 4)
def _bt_inputs(scale: str):
    from parallax.backtest.costs import CostModel
    from parallax.backtest.engine import BTParams
    from parallax.risk.limits import Limits
    return (BTParams.from_yaml("config/signals.yaml", scale), CostModel.from_yaml("config/costs.yaml"),
            Limits.from_yaml("config/risk_limits.yaml"))


def _print_bt(res) -> None:
    m = res.metrics
    typer.echo(f"PIT path: {res.pit_mode} | {res.daily['date'].min()} .. {res.daily['date'].max()} "
               f"| trial #{m['trial_id']}")
    for k in ("start_nav", "end_nav", "total_return", "ann_return", "sharpe", "max_drawdown", "psr", "dsr",
              "n_trials", "n_trades", "round_trips", "hit_rate", "avg_holding_days", "turnover_ann", "total_costs",
              "cost_drag_ann", "avg_gross_pct", "avg_net_pct", "n_rejections", "n_skipped"):
        v = m[k]
        typer.echo(f"  {k:<18} {v:,.4f}" if isinstance(v, float) else f"  {k:<18} {v}")
    for c in res.caveats:
        typer.echo(f"  - {c}")


@app.command()
def backtest(basket: str = typer.Option("live", help="live | cybersecurity"),
             scale: str = typer.Option("small", help="small ($15k, whole shares) | large ($1M, fractional)"),
             start: str = typer.Option(None, help="first trading day YYYY-MM-DD (default: first full window)"),
             end: str = typer.Option(None, help="last day (default: config backtest.end, before the holdout)")) -> None:
    """Backtest the PCA-RV signal with frozen params. Logged as a hypothesis trial; respects the holdout."""
    from datetime import date as _date

    from parallax.backtest.engine import run_backtest
    from parallax.data import universe
    from parallax.data.series_store import SeriesStore
    guard, reg, rvp = _rv_context()
    btp, costs, limits = _bt_inputs(scale)
    res = run_backtest(SeriesStore(DATA), universe.basket_names(basket),
                       end=_date.fromisoformat(end) if end else btp.end, rv=rvp, bt=btp, costs=costs, limits=limits,
                       guard=guard, registry=reg, results_path=STATE / "backtests.jsonl",
                       start=_date.fromisoformat(start) if start else None, basket=f"{basket}|{scale}")
    _print_bt(res)


@app.command("holdout-eval")
def holdout_eval_cmd(reason: str = typer.Option(..., help="why you are spending the holdout now"),
                     basket: str = "live", scale: str = "small",
                     i_understand_this_burns_the_holdout: bool = typer.Option(
                         False, "--i-understand-this-burns-the-holdout")) -> None:
    """ONE-SHOT test on the locked holdout with frozen params. Permanently burns the holdout."""
    if not i_understand_this_burns_the_holdout:
        raise typer.Exit("Refusing: add --i-understand-this-burns-the-holdout. You only get to do this once.")
    from parallax.backtest.engine import holdout_eval
    from parallax.data import universe
    from parallax.data.series_store import SeriesStore
    guard, reg, rvp = _rv_context()
    btp, costs, limits = _bt_inputs(scale)
    res = holdout_eval(SeriesStore(DATA), universe.basket_names(basket), reason=reason, rv=rvp, bt=btp, costs=costs,
                       limits=limits, guard=guard, registry=reg, results_path=STATE / "backtests.jsonl",
                       basket=f"{basket}|{scale}")
    _print_bt(res)


# ---------------------------------------------------------------- fixed income (Phase 5, research only)
def _fi_cfg() -> dict:
    return __import__("yaml").safe_load(Path("config/signals.yaml").read_text())["fixed_income"]


@app.command()
def bond(coupon: float = typer.Option(..., help="annual coupon, percent (4.25)"),
         maturity: str = typer.Option(..., help="YYYY-MM-DD"),
         yld: float = typer.Option(None, "--yield", help="yield, percent"),
         price: float = typer.Option(None, help="clean price per 100 (instead of --yield)"),
         settle: str = typer.Option(None, help="settlement date (default: next Fed business day)"),
         dated: str = typer.Option(None, help="dated date (default: 10y before maturity)"),
         convention: str = typer.Option("treasury", help="treasury | street")) -> None:
    """Bond calculator: price/yield, accrued, durations, DV01, convexity, key-rate durations."""
    from datetime import date as _d

    from parallax.data.series_store import SeriesStore
    from parallax.fixed_income import bonds as B
    from parallax.fixed_income.curve import build_curve, key_rate_durations
    from parallax.fixed_income.data import latest_curve, par_wide
    mat = _d.fromisoformat(maturity)
    s = _d.fromisoformat(settle) if settle else B.settlement_date(_d.today())
    b = B.Bond(coupon / 100, mat, _d.fromisoformat(dated) if dated else B.add_months(mat, -120))
    if (yld is None) == (price is None):
        raise typer.BadParameter("give exactly one of --yield or --price")
    y = yld / 100 if yld is not None else B.yield_from_price(b, price, s, convention)
    clean = B.price_from_yield(b, y, s, convention)
    typer.echo(f"settle {s}  convention {convention}")
    ai = B.accrued(b, s)
    for k, v in (("yield %", y * 100), ("clean", clean), ("accrued", ai), ("dirty", clean + ai),
                 ("macaulay dur", B.macaulay_duration(b, y, s, convention)),
                 ("modified dur", B.modified_duration(b, y, s, convention)),
                 ("DV01 / 100", B.dv01(b, y, s, convention)), ("DV01 / $1mm", B.dv01(b, y, s, convention) * 1e4),
                 ("convexity", B.convexity(b, y, s, convention))):
        typer.echo(f"  {k:<14} {v:,.6f}")
    w = par_wide(SeriesStore(DATA), datetime.now(UTC), _fi_cfg()["tenors"])
    if w.height:
        d, ten, par = latest_curve(w)
        krd = key_rate_durations(b, s, build_curve(ten, par))
        typer.echo(f"key-rate durations on the {d} par curve: " + ", ".join(f"{k}y={v:.3f}" for k, v in krd.items()))


@app.command()
def flies() -> None:
    """Treasury butterflies on the par curve: level, z, 50/50 and PCA weights, roll-down. Research only."""
    from parallax.data.series_store import SeriesStore
    from parallax.fixed_income.butterfly import (
        FI_CAVEATS,
        FITicket,
        fly_history,
        rolldown_bp,
        tenor_dv01,
        tenor_years,
        weights_5050,
    )
    from parallax.fixed_income.data import par_wide
    cfg = _fi_cfg()
    w = par_wide(SeriesStore(DATA), datetime.now(UTC), cfg["tenors"])
    if not w.height:
        raise typer.Exit("no Treasury curve stored: run `parallax fetch treasury`")
    last = w.drop_nulls().tail(1).to_dicts()[0]
    curve = {tenor_years(k): v for k, v in last.items() if k != "obs_date"}
    h = cfg["rolldown_months"] / 12
    for legs in cfg["flies"]:
        hist = fly_history(w, tuple(legs), cfg["fly_z_window"], cfg["pca_window"]).drop_nulls()
        r = hist.tail(1).to_dicts()[0]
        name = "s".join(lab.removesuffix("Y") for lab in legs) + "s"
        typer.echo(f"\n{name} fly on {r['obs_date']}: {r['fly_bp']:+.1f}bp  z={r['z']:+.2f}")
        rd = [rolldown_bp(curve, tenor_years(lab), h) for lab in legs]
        for label, ws, wl in (("50/50 DV01", *[weights_5050()[k] for k in ("short", "long")]),
                              ("PCA (level+slope neutral)", r["w_short_pca"], r["w_long_pca"])):
            roll = ws * rd[0] + rd[1] + wl * rd[2]
            typer.echo(f"  {label:<26} wings {ws:+.2f}/{wl:+.2f} DV01 per body DV01 | "
                       f"{cfg['rolldown_months']}m roll-down {roll:+.2f}bp (body-DV01 units)")
        dv = {lab: tenor_dv01(tenor_years(lab), curve[tenor_years(lab)] / 100) for lab in legs}
        t = FITicket(name, [(legs[0], -0.5), (legs[1], 1.0), (legs[2], -0.5)], dv01_target=10.0,
                     rationale=f"z={r['z']:+.2f}", as_of=r["obs_date"])
        typer.echo("  per $10/bp body (50/50): " + ", ".join(
            f"{lab} {wt * 10 / dv[lab] * 1e6:+,.0f} face" for lab, wt in t.legs)
            + " | micro yield futures: " + ", ".join(f"{k} {v:+.1f}" for k, v in t.micro_yield_futures_lots().items()))
    for c in FI_CAVEATS:
        typer.echo(f"  - {c}")


@app.command("curve-oos")
def curve_oos() -> None:
    """Pre-registered out-of-sample test: does the curve-PCA residual revert? Logged trials, pre-holdout."""
    import json

    from parallax.data.series_store import SeriesStore
    from parallax.fixed_income.curve_oos import run_oos
    from parallax.fixed_income.data import par_wide
    cfg = _fi_cfg()
    o = cfg["curve_oos"]
    guard, reg, _ = _rv_context()
    w = par_wide(SeriesStore(DATA), datetime.now(UTC), cfg["oos_tenors"], o["start"], o["end"]).drop_nulls()
    y = w.drop("obs_date").to_numpy()
    tenors = [c.removeprefix("UST_PAR_") for c in w.columns[1:]]
    res = run_oos(y, tenors, w["obs_date"].to_list(), windows=o["windows"], k=o["k"], lookback=o["lookback"],
                  horizon=o["horizon"], guard=guard, registry=reg, dataset="treasury_par")
    with (STATE / "curve_oos.jsonl").open("a") as f:
        for r in res:
            f.write(json.dumps(r, default=str) + "\n")
    for r in res:
        p = r["pooled"]
        typer.echo(f"\nwindow={r['params']['window']} (trial #{r['trial_id']}): pooled reversion IC "
                   f"{p['reversion_ic']:+.3f}, t={p['t_stat']:+.2f}, n={p['n_nonoverlap']}")
        for t, v in r["per_tenor"].items():
            typer.echo(f"  {t:<4} IC {v['reversion_ic']:+.3f}  t {v['t_stat']:+.2f}  "
                       f"half-life {v['half_life_obs']:.1f}")
    for c in res[0]["caveats"]:
        typer.echo(f"  - {c}")


# ---------------------------------------------------------------- vol (Phase 6, research only)
def _vol_cfg() -> dict:
    return __import__("yaml").safe_load(Path("config/signals.yaml").read_text())["vol"]


@app.command("vol-surface")
def vol_surface(ticker: str = "TLT") -> None:
    """Implied-vol smile and term structure from the latest option snapshot (Black-76, OTM only)."""
    import polars as pl

    from parallax.data.series_store import SeriesStore
    from parallax.data.sources.options import read_snapshots
    from parallax.vol.compare import VOL_CAVEATS, _rate_fn
    from parallax.vol.surface import FILTERS_DEFAULT, atm_vol, build_surface, constant_maturity_atm, skew
    cfg = _vol_cfg()
    snaps = read_snapshots(DATA, ticker, datetime.now(UTC))
    if snaps.is_empty():
        raise typer.Exit(f"no {ticker} snapshots: run `parallax fetch options`")
    ts = snaps["known_time"].max()
    rate, _ = _rate_fn(SeriesStore(DATA), ts)
    if rate is None:
        raise typer.Exit("no Treasury curve stored: run `parallax fetch treasury`")
    s = build_surface(snaps.filter(pl.col("known_time") == ts), ts, rate,
                      {**FILTERS_DEFAULT, **cfg["quote_filters"]}, cfg["parity_strikes"])
    typer.echo(f"{ticker} snapshot {ts} | {s.quotes.height} OTM quotes kept | "
               f"30d ATM vol {constant_maturity_atm(s, cfg['cm_days']):.2%}")
    for e in sorted(s.forwards):
        typer.echo(f"  {e}  F={s.forwards[e]:.2f}  ATM {atm_vol(s, e):.2%}  skew(-/+{cfg['skew_k']:.2f}) "
                   f"{skew(s, e, cfg['skew_k']):+.2%}")
    for c in VOL_CAVEATS:
        typer.echo(f"  - {c}")


@app.command("vol-compare")
def vol_compare_cmd(ticker: str = "TLT") -> None:
    """Implied vs realized vol per snapshot (price-vol space; approximate yield-vol view)."""
    import polars as pl

    from parallax.data.series_store import SeriesStore
    from parallax.vol.compare import VOL_CAVEATS, vol_compare
    t = vol_compare(SeriesStore(DATA), DATA, ticker, _vol_cfg())
    with pl.Config(tbl_cols=20, float_precision=4, tbl_width_chars=200):
        typer.echo(t)
    for c in VOL_CAVEATS:
        typer.echo(f"  - {c}")


@app.command("vol-manual-add")
def vol_manual_add(instrument: str = typer.Option(..., help="e.g. 'swaption 1y10y'"),
                   vol_bp: float = typer.Option(..., help="normal vol, bp/year"),
                   obs_date: str = typer.Option(..., help="date the quote refers to, YYYY-MM-DD"),
                   source: str = typer.Option(..., help="PUBLIC source you can cite (never employer data)")) -> None:
    """Record a hand-entered implied vol, known from now on (cannot be backdated)."""
    from datetime import date as _d

    from parallax.data.series_store import SeriesStore
    from parallax.vol.manual import add_manual_vol
    n = add_manual_vol(SeriesStore(DATA), instrument, vol_bp, _d.fromisoformat(obs_date), source)
    typer.echo("recorded" if n else "already recorded (same value)")


# ---------------------------------------------------------------- research agents (Phase 7)
def _research_cfg() -> dict:
    return __import__("yaml").safe_load(Path("config/research.yaml").read_text())


@fetch_app.command("filings")
def fetch_filings_cmd(tickers: list[str] = typer.Argument(None, help="default: live book + cybersecurity")) -> None:
    """10-K/10-Q sections and earnings press releases from EDGAR. Needs SEC_USER_AGENT."""
    from parallax.data import universe
    from parallax.data.docstore import DocStore
    from parallax.data.raw_cache import RawCache
    from parallax.data.sources import edgar
    from parallax.data.sources.filings import fetch_filings
    from parallax.data.sources.http import Fetcher
    tk = tickers or sorted(set(universe.live_book()) | set(universe.basket("cybersecurity")))
    try:
        res = fetch_filings(tk, DATA, RawCache(DATA), DocStore(DATA), lambda ua, gap: Fetcher(ua, gap))
    except edgar.MissingUserAgent as e:
        raise typer.Exit(str(e)) from e
    for t, n in res.items():
        typer.echo(f"{t}: " + ("not an SEC registrant" if n < 0 else f"{n} new document sections"))


@fetch_app.command("news")
def fetch_news_cmd(tickers: list[str] = typer.Argument(None, help="default: live book + cybersecurity")) -> None:
    """Headlines only (GDELT; credit: The GDELT Project). One request per ticker, 6s apart."""
    from parallax.data import universe
    from parallax.data.docstore import DocStore
    from parallax.data.raw_cache import RawCache
    from parallax.data.sources.gdelt import fetch_headlines
    from parallax.data.sources.http import Fetcher
    cfg = _research_cfg()
    tk = tickers or sorted(set(universe.live_book()) | set(universe.basket("cybersecurity")))
    f = Fetcher(min_interval_s=cfg["news"]["gdelt_min_interval_s"])
    try:
        res = fetch_headlines({t: cfg["names"].get(t, t) for t in tk}, DocStore(DATA), RawCache(DATA), f)
    finally:
        f.close()
    for t, n in res.items():
        msg = {-1: "rate limited by GDELT, try later", -2: "query rejected by GDELT (see raw cache)"}
        typer.echo(f"{t}: " + msg.get(n, f"{n} new headlines"))


@app.command("docs-status")
def docs_status() -> None:
    """Documents in the point-in-time document store, by ticker and kind."""
    import polars as pl

    from parallax.data.docstore import DocStore
    summ = DocStore(DATA).summary()
    if summ.is_empty():
        raise typer.Exit("no documents yet: `parallax fetch filings` (needs SEC_USER_AGENT) / `parallax fetch news`")
    with pl.Config(tbl_rows=200):
        typer.echo(summ)


def _agent_ctx():
    from parallax.core.event_log import JsonlEventLog
    from parallax.research.llm import AnthropicClient, SpendGuard
    c = _research_cfg()
    a, g = c["analyst"], c["spend_guard"]
    llm = AnthropicClient(a["model"], a["effort"], a["refusal_fallback"], a["max_tokens"])
    return llm, JsonlEventLog(STATE / "events.jsonl"), SpendGuard(STATE / "llm_spend.jsonl", g["max_calls_per_day"],
                                                                  g["max_usd_per_day"]), c


def _estimate(chars: int) -> str:
    tok = chars / 4
    return f"~{tok:,.0f} input tokens, roughly ${tok * 4e-6 * 1.25 + 4000 * 20e-6:.2f} (Opus 5.5, first call)"


@app.command()
def analyst(ticker: str, as_of: str = typer.Option(None, help="YYYY-MM-DD (default: now)"),
            profile: bool = typer.Option(False, help="service profile instead of a thesis (cybersecurity)"),
            yes: bool = typer.Option(False, "--yes", help="confirm the paid API call")) -> None:
    """Analyst agent: cited thesis (or service profile) from filings known at as_of. Costs money."""
    from parallax.data.docstore import DocStore
    from parallax.data.series_store import SeriesStore
    from parallax.research.analyst import AnalystAgent
    from parallax.research.facts import equity_facts
    ts = datetime.fromisoformat(as_of).replace(tzinfo=UTC) if as_of else datetime.now(UTC)
    t = ticker.upper()
    docs = DocStore(DATA).as_of(t, ts)
    filings = [d for d in docs if d.kind != "headline"]
    if not filings:
        raise typer.Exit(f"no filings for {t} known at {ts:%Y-%m-%d}: run `parallax fetch filings {t}`")
    budget = _research_cfg()["analyst"]["budget_chars"]
    typer.echo(f"{len(filings)} filing sections known at {ts:%Y-%m-%d}. Estimate: "
               f"{_estimate(min(budget, sum(len(d.body) for d in filings)))}")
    if ts.date() < datetime.now(UTC).date():
        typer.echo("NOTE: past as-of date. Documents are point-in-time, but the model's training data may "
                   "include later events; do not backtest on historical theses.")
    if not yes:
        raise typer.Exit("Add --yes to make the paid API call.")
    llm, log, guard, cfg = _agent_ctx()
    a = AnalystAgent(llm, log, guard)
    if profile:
        r = a.service_profile(t, docs, ts)
        typer.echo(f"status: {r.status}  cost ${r.cost_usd:.3f}")
        if r.profile:
            typer.echo(r.profile.model_dump_json(indent=2))
    else:
        facts = equity_facts(SeriesStore(DATA), t, ts)
        r = a.write_thesis(t, docs, ts, facts, budget_chars=cfg["analyst"]["budget_chars"])
        typer.echo(f"status: {r.status}  thesis_id: {r.thesis_id}  cost ${r.cost_usd:.3f}")
        if r.thesis:
            typer.echo(r.thesis.model_dump_json(indent=2))
    for x in r.reasons:
        typer.echo(f"  - {x}")


@app.command("fi-note")
def fi_note_cmd(yes: bool = typer.Option(False, "--yes", help="confirm the paid API call")) -> None:
    """Fixed-income RV note from deterministic outputs (flies, curve-PCA test, vol). Research only."""
    import json

    from parallax.data.series_store import SeriesStore
    from parallax.fixed_income.butterfly import fly_history
    from parallax.fixed_income.data import par_wide
    from parallax.research.fi_note import write_fi_note
    cfg = _fi_cfg()
    w = par_wide(SeriesStore(DATA), datetime.now(UTC), cfg["tenors"])
    facts: dict = {}
    for legs in cfg["flies"]:
        h = fly_history(w, tuple(legs), cfg["fly_z_window"], cfg["pca_window"]).drop_nulls()
        if h.height:
            r = h.tail(1).to_dicts()[0]
            key = "fly_" + "s".join(lab.removesuffix("Y") for lab in legs) + "s"
            facts.update({f"{key}_bp": round(r["fly_bp"], 2), f"{key}_z": round(r["z"], 2)})
    oos = STATE / "curve_oos.jsonl"
    if oos.exists():
        for line in oos.read_text().splitlines()[-2:]:
            r = json.loads(line)
            facts[f"curve_oos_w{r['params']['window']}_ic"] = round(r["pooled"]["reversion_ic"], 3)
    typer.echo(f"facts: {facts}")
    if not yes:
        raise typer.Exit("Add --yes to make the paid API call.")
    llm, log, guard, _ = _agent_ctx()
    r = write_fi_note(llm, log, guard, facts)
    typer.echo(f"status: {r.status}  cost ${r.cost_usd:.3f}")
    if r.note:
        typer.echo(r.note.model_dump_json(indent=2))
    for x in r.reasons:
        typer.echo(f"  - {x}")


# ---------------------------------------------------------------- red team + quant researcher (Phase 8)
quant_app = typer.Typer(help="Quant researcher: menu-bound proposals, PM approval, deterministic runs.")
app.add_typer(quant_app, name="quant")


def _thesis_event(thesis_id: str):
    from parallax.core.event_log import JsonlEventLog
    from parallax.core.events import EventType
    for e in reversed(JsonlEventLog(STATE / "events.jsonl").replay(types=[EventType.THESIS_WRITTEN])):
        if e.payload.get("thesis_id") == thesis_id:
            return e
    raise typer.Exit(f"no verified thesis {thesis_id} in the event log")


@app.command("red-team")
def red_team_cmd(thesis_id: str) -> None:
    """Red-team a verified thesis on a LOCAL Ollama model (different family from the analyst). Free."""
    from parallax.core.event_log import JsonlEventLog
    from parallax.data import universe
    from parallax.data.docstore import DocStore
    from parallax.data.series_store import SeriesStore
    from parallax.pm.book import load_book
    from parallax.research.crowding import crowding_stats
    from parallax.research.llm import OllamaClient
    from parallax.research.red_team import RedTeamAgent
    cfg = _research_cfg()
    ev = _thesis_event(thesis_id)
    t, as_of = ev.payload["ticker"], datetime.fromisoformat(ev.payload["as_of"])
    basket = universe.basket_names("cybersecurity" if t in universe.basket("cybersecurity") else "live")
    crowd = crowding_stats(SeriesStore(DATA), t, load_book(_book_path()), as_of, basket)
    rt = cfg["red_team"]
    agent = RedTeamAgent(OllamaClient(rt["model"], rt["host"], rt["num_ctx"]), JsonlEventLog(STATE / "events.jsonl"),
                         None, analyst_family=cfg["analyst"]["family"])
    r = agent.review(thesis_id, DocStore(DATA).as_of(t, as_of), as_of, ev.payload.get("facts", {}), crowd)
    typer.echo(f"status: {r.status}  verdict: {r.verdict}  review: {r.review_id}")
    for p in r.points:
        typer.echo(f"  [{p['status']}] {p['kind']}: {p['text']}")
    for x in r.reasons:
        typer.echo(f"  - {x}")


@app.command("journal-override")
def journal_override(thesis_id: str, reason: str = typer.Option(..., help="why you proceed despite the red team")
                     ) -> None:
    """Log a PM override of a red-team 'reject' (permanent record)."""
    from parallax.core.event_log import JsonlEventLog
    from parallax.pm.journal import override_red_team
    ev = _thesis_event(thesis_id)
    override_red_team(JsonlEventLog(STATE / "events.jsonl"), thesis_id, ev.payload["ticker"], reason)
    typer.echo("override recorded")


def _quant_lab():
    from datetime import date as _d

    from parallax.backtest.holdout import HoldoutGuard
    from parallax.backtest.registry import HypothesisRegistry
    from parallax.core.event_log import JsonlEventLog
    from parallax.research.llm import AnthropicClient, SpendGuard
    from parallax.research.quant import QuantLab
    cfg = _research_cfg()
    q, g = cfg["quant"], cfg["spend_guard"]
    hold = HoldoutGuard.from_yaml("config/holdout.yaml", HypothesisRegistry(STATE / "hypotheses.jsonl")).start

    class _Lazy:                                         # only build the paid client when actually needed
        model, family = q["model"], "anthropic"

        def complete_json(self, *a):
            return AnthropicClient(q["model"], q["effort"]).complete_json(*a)
    assert isinstance(hold, _d)
    return QuantLab(STATE / "quant.jsonl", _Lazy(), JsonlEventLog(STATE / "events.jsonl"),
                    SpendGuard(STATE / "llm_spend.jsonl", g["max_calls_per_day"], g["max_usd_per_day"]),
                    holdout_start=hold, batch_cap=q["batch_cap"], monthly_cap=q["monthly_cap"])


def quant_context() -> str:
    import json

    from parallax.research.quant import past_results
    past = past_results(STATE / "backtests.jsonl", STATE / "hypotheses.jsonl")[-30:]
    rows = [{"trial": r["trial_id"], **{k: r["params"].get(k) for k in ("basket", "window", "k", "entry",
                                                                         "adf_crit", "start", "end")},
             **{k: r["metrics"].get(k) for k in ("sharpe", "dsr", "n_trials", "round_trips")}} for r in past]
    return f"Past backtest trials (pre-holdout only): {json.dumps(rows, default=str)}"


@quant_app.command("propose")
def quant_propose(yes: bool = typer.Option(False, "--yes", help="confirm the paid API call")) -> None:
    """Ask the quant researcher for up to 5 menu-bound proposals (paid Claude call)."""
    if not yes:
        raise typer.Exit("Add --yes to make the paid API call.")
    for i in _quant_lab().propose(quant_context()):
        typer.echo(i)
    quant_list()


@quant_app.command("list")
def quant_list() -> None:
    """Show proposals and their status."""
    for p in _quant_lab().all():
        typer.echo(f"{p['id']}  {p['status']:<9} {p.get('params', {}).get('kind', '?')}  "
                   f"{p['reason'][:80] if p['reason'] else ''}")


@quant_app.command("approve")
def quant_approve(proposal_id: str) -> None:
    _quant_lab().approve(proposal_id)
    typer.echo("approved")


@quant_app.command("decline")
def quant_decline(proposal_id: str, reason: str = typer.Option(...)) -> None:
    _quant_lab().decline(proposal_id, reason)
    typer.echo("declined")


@quant_app.command("run")
def quant_run(proposal_id: str) -> None:
    """Run an APPROVED proposal with deterministic code (logged trial; counts toward the monthly cap)."""
    from parallax.research.quant_runner import make_runner
    typer.echo(_quant_lab().run(proposal_id, make_runner(DATA, STATE)))


@quant_app.command("memo")
def quant_memo(proposal_ids: list[str], yes: bool = typer.Option(False, "--yes")) -> None:
    """Memo on completed runs; every number must match the results (paid Claude call)."""
    if not yes:
        raise typer.Exit("Add --yes to make the paid API call.")
    r = _quant_lab().memo(proposal_ids)
    typer.echo(f"status: {r.status}")
    if r.note:
        typer.echo(r.note.model_dump_json(indent=2))
    for x in r.reasons:
        typer.echo(f"  - {x}")


# ---------------------------------------------------------------- PM cockpit (Phase 9)
queue_app = typer.Typer(help="Ticket queue: drafts -> accept/dismiss -> export for manual entry -> placed.")
app.add_typer(queue_app, name="queue")
journal_app = typer.Typer(help="Decision journal.")
app.add_typer(journal_app, name="journal")


def setup_status() -> dict:
    from parallax.pm.setup import setup_status as _s
    return _s("config")


def _brief_ctx():
    from parallax.core.event_log import JsonlEventLog
    from parallax.data import universe
    from parallax.data.docstore import DocStore
    from parallax.data.series_store import SeriesStore
    from parallax.pm.book import load_book
    from parallax.pm.morning_brief import BriefContext
    from parallax.risk.limits import Limits
    return BriefContext(store=SeriesStore(DATA), docs=DocStore(DATA), log=JsonlEventLog(STATE / "events.jsonl"),
                        book=load_book(_book_path()), limits=Limits.from_yaml("config/risk_limits.yaml"),
                        kill=KillSwitch(STATE / "KILL"), now=datetime.now(UTC), state_dir=STATE,
                        basket=universe.live_book(), env=setup_status(), data_root=DATA)


def _queue():
    from parallax.core.event_log import JsonlEventLog
    from parallax.pm.queue import TicketQueue
    from parallax.risk.engine import RiskEngine
    from parallax.risk.limits import Limits
    return TicketQueue(STATE / "queue.jsonl", JsonlEventLog(STATE / "events.jsonl"),
                       RiskEngine(Limits.from_yaml("config/risk_limits.yaml"), KillSwitch(STATE / "KILL")))


@queue_app.command("build")
def queue_build() -> None:
    """Draft entries from verified theses and exits for expired horizons (all risk-checked)."""
    from parallax.data.series_store import SeriesStore
    from parallax.pm.book import load_book
    ids = _queue().build(SeriesStore(DATA), load_book(_book_path()), datetime.now(UTC), 0.025)
    typer.echo(f"{len(ids)} new draft(s)")
    queue_list()


@queue_app.command("list")
def queue_list() -> None:
    for d in _queue().all():
        t = d["ticket"]
        typer.echo(f"{d['id']}  {d['status']:<9} {d['kind']:<5} {t['side']} {t['qty']:g} {t['symbol']} "
                   f"@ {t['ref_price']:.2f}  risk={'ok' if d['risk']['approved'] else '; '.join(d['risk']['reasons'])}")


@queue_app.command("accept")
def queue_accept(draft_id: str, rationale: str = typer.Option(..., help="why, written before the outcome")) -> None:
    _queue().accept(draft_id, rationale)
    typer.echo("accepted")


@queue_app.command("dismiss")
def queue_dismiss(draft_id: str, reason: str = typer.Option(...)) -> None:
    _queue().dismiss(draft_id, reason)
    typer.echo("dismissed")


@queue_app.command("export")
def queue_export(draft_ids: list[str]) -> None:
    """Print accepted tickets as CSV for manual entry at your broker."""
    typer.echo(_queue().export(draft_ids))


@queue_app.command("placed")
def queue_placed(draft_id: str, price: float = typer.Option(...), qty: float = typer.Option(...)) -> None:
    """Record that YOU placed this at your broker. Then update your book (UI Book tab)."""
    _queue().mark_placed(draft_id, price, qty)
    typer.echo("recorded; remember to update your book")


@journal_app.command("review")
def journal_review() -> None:
    """EX-POST outcomes of your decisions (5/21/63 sessions later), including red-team overrides."""
    import polars as pl

    from parallax.core.event_log import JsonlEventLog
    from parallax.data.series_store import SeriesStore
    from parallax.pm.journal import outcome_review
    with pl.Config(tbl_rows=100, tbl_cols=12, float_precision=3):
        typer.echo(outcome_review(JsonlEventLog(STATE / "events.jsonl"), SeriesStore(DATA), datetime.now(UTC)))
