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
def brief() -> None:
    """Print the morning brief."""
    from parallax.pm.morning_brief import build
    typer.echo(build())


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
                 red_team_done: bool = False, rationale: str = "") -> None:
    """Run a ticket through the deterministic risk engine and print it for manual entry."""
    from parallax.core.event_log import JsonlEventLog
    from parallax.pm.book import load_book
    from parallax.pm.tickets import propose_ticket, to_text
    from parallax.risk.engine import RiskEngine
    from parallax.risk.limits import Limits
    from parallax.risk.types import TradeTicket

    t = TradeTicket(symbol.upper(), side.lower(), qty, price, thesis_id=thesis_id,  # type: ignore[arg-type]
                    red_team_done=red_team_done, rationale=rationale, as_of=datetime.now(UTC))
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
    c = cumulative_residual(rolling_residuals(y, window, k), lookback)
    z = zscore(c, window)
    typer.echo("half-life (obs): " + ", ".join(f"{t}={half_life(c[:, j]):.1f}" for j, t in enumerate(tenors)))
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
    f = Fetcher()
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
                  expiries: int = 8) -> None:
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
