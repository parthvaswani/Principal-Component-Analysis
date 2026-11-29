"""Event-replay backtester for the PCA relative-value signal.

Day loop over sessions (all inputs known by each day's close):
  open  : apply ex-date splits/dividends; fill orders decided at the PREVIOUS close at today's
          open +/- the half-spread estimated from data up to the previous day; commissions.
  close : accrue borrow on shorts, mark to market, then compute the signal with the same
          `signal_table` used live, decide exits/entries, and run every ticket through the same
          RiskEngine used for live tickets. Approved tickets fill at the next open.

PIT paths: "fast" builds returns once (exact unless prices/actions were revised later);
"strict" rebuilds the signal inputs from the store as of each day. "auto" picks strict when
the store holds revisions inside the window. Fills and marks use the best-known prices (they
are the simulated outcome, not a decision input).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
import yaml

from parallax.data import known_time as kt
from parallax.data.series_store import SeriesStore
from parallax.data.sources.prices import BARS
from parallax.risk.engine import RiskEngine
from parallax.risk.killswitch import KillSwitch
from parallax.risk.limits import Limits
from parallax.risk.types import Portfolio, TradeTicket
from parallax.signals.pca_rv import RVParams, signal_table
from parallax.signals.returns import actions_by_day, basket_returns, raw_panel

from .account import SimAccount
from .costs import CostModel, trailing_half_spread
from .holdout import HoldoutGuard
from .registry import HypothesisRegistry, params_hash
from .stats import deflated_sharpe, max_drawdown, probabilistic_sharpe, sharpe

__all__ = ["BTParams", "BacktestResult", "HypothesisRegistry", "replay_dates", "run_backtest"]

PIT = Literal["auto", "fast", "strict"]
THESIS = "systematic:pca_rv"

BT_CAVEATS = [
    "Survivorship: today's basket, no delisted names. Results are biased upward and cannot be fixed with free data.",
    "Early years have few names (many AV listings are 2020-2024), so PCA there is thin.",
    "Borrow uses a default fee unless you set per-name rates; hard-to-borrow small caps may not have been "
    "shortable at all.",
    "Fills at the open +/- an estimated half-spread; opening-auction slippage beyond that is not modelled.",
    "Deflated Sharpe accounts for the number of variants tried (hypothesis registry). Treat anything below "
    "~0.95 as noise.",
    "Simulation only. Parallax never places orders.",
]


@dataclass(frozen=True)
class BTParams:
    exit_long: float = -0.5
    exit_short: float = 0.75
    exit_on_invalid: bool = True
    position_pct: float = 0.025
    start_nav: float = 15_000.0
    fractional: bool = False
    end: date | None = None

    @classmethod
    def from_yaml(cls, path: str | Path, scale: str = "small") -> BTParams:
        d = yaml.safe_load(Path(path).read_text())["backtest"]
        sc = d["scales"][scale]
        end = d.get("end")
        return cls(exit_long=float(d["exit_long"]), exit_short=float(d["exit_short"]),
                   exit_on_invalid=bool(d["exit_on_invalid"]), position_pct=float(d["position_pct"]),
                   start_nav=float(sc["start_nav"]), fractional=bool(sc["fractional"]),
                   end=end if isinstance(end, date) or end is None else date.fromisoformat(str(end)))


@dataclass
class BacktestResult:
    daily: pl.DataFrame
    trades: pl.DataFrame
    rejections: list[dict]
    skipped: list[str]
    metrics: dict
    pit_mode: str
    caveats: list[str] = field(default_factory=lambda: list(BT_CAVEATS))


def replay_dates(start: datetime, end: datetime, step_days: int = 1):
    t = start
    while t <= end:
        yield t
        t += timedelta(days=step_days)


def _has_revisions(store: SeriesStore, names: list[str], end: date) -> bool:
    keys = [f"{n}|{f}" for n in names for f in ("close",)]
    h = store.history(BARS).filter(pl.col("series").is_in(keys) & (pl.col("obs_date") <= end))
    a = store.history("corp_actions").filter(pl.col("obs_date") <= end)
    return bool((h.height and h["vintage"].max() > 1) or (a.height and a["vintage"].max() > 1))


def run_backtest(store: SeriesStore, names: list[str], *, end: date, rv: RVParams, bt: BTParams, costs: CostModel,
                 limits: Limits, guard: HoldoutGuard, registry: HypothesisRegistry, results_path: str | Path,
                 start: date | None = None, basket: str = "", pit: PIT = "auto") -> BacktestResult:
    ts_end = kt.equity_close(end)
    close_w = raw_panel(store, names, ts_end, "close").filter(pl.col("obs_date") <= end)
    dates = close_w["obs_date"].to_list()
    W = rv.window
    if len(dates) <= W + 1:
        raise ValueError(f"only {len(dates)} sessions up to {end}; need more than window={W}+1")
    guard.assert_research_safe(dates)
    mode = pit if pit != "auto" else ("strict" if _has_revisions(store, names, end) else "fast")

    def panel(fld: str) -> np.ndarray:
        w = raw_panel(store, names, ts_end, fld)
        return close_w.select("obs_date").join(w, on="obs_date", how="left").select(names).to_numpy().astype(float)

    C = close_w.select(names).to_numpy().astype(float)
    OPEN, H, L = panel("open"), panel("high"), panel("low")
    HS = np.column_stack([trailing_half_spread(H[:, j], L[:, j], costs.spread_lookback_days,
                                               costs.half_spread_floor_bps) for j in range(len(names))])
    splits, divs = actions_by_day(store, names, ts_end)
    if mode == "fast":
        rdates, R_all, _ = basket_returns(store, names, ts_end)
        ridx = {d: i for i, d in enumerate(rdates)}

    acct = SimAccount(bt.start_nav, costs, bt.fractional)
    engine = RiskEngine(limits, KillSwitch(Path(results_path).parent / ".backtest_kill_never_engaged"))
    # Measure performance only from the first day the signal can exist: k+2 names with a full window
    # (signal_table's own requirement). Earlier days, when the basket barely existed, are not counted.
    have = np.isfinite(C)
    full = np.array([(have[max(0, i - W):i + 1].all(axis=0)).sum() for i in range(len(dates))])
    first = next((i for i in range(W, len(dates)) if full[i] >= rv.k + 2), len(dates) - 1)
    if start is not None:
        first = max(first, next((i for i, d in enumerate(dates) if d >= start), len(dates)))
    last_px = {n: float(C[first - 1, j]) for j, n in enumerate(names) if np.isfinite(C[first - 1, j])}
    pending: list[tuple[str, str, float, date]] = []          # (name, kind, shares, signal_date)
    daily, trades, rejections, skipped = [], [], [], []
    hwm = prev_nav = bt.start_nav
    prev_tot = dict(acct.totals)
    entry: dict[str, tuple[float, date]] = {}                 # name -> (cost basis per share, fill date)
    round_trips: list[tuple[float, int]] = []

    for i in range(first, len(dates)):
        d = dates[i]
        # ---- open: corporate actions, then yesterday's decisions fill at today's open
        sp, dv = splits.get(d, {}), divs.get(d, {})
        acct.apply_actions(sp, dv)
        for n, r in sp.items():
            if n in entry:
                entry[n] = (entry[n][0] / r, entry[n][1])
        for n, kind, shares, sig_day in pending:
            j = names.index(n)
            if kind == "open":
                shares *= sp.get(n, 1.0)
            else:
                shares = -acct.positions.get(n, 0.0)
            if shares == 0:
                continue
            if not np.isfinite(OPEN[i, j]):
                skipped.append(f"{d} {n}: no open price, {kind} not filled")
                continue
            hs = float(HS[i - 1, j])
            px, comm = acct.fill(n, shares, float(OPEN[i, j]), hs)
            trades.append({"signal_date": sig_day, "fill_date": d, "ticker": n, "kind": kind, "shares": shares,
                           "open": float(OPEN[i, j]), "half_spread": hs, "fill_price": px, "commission": comm})
            if kind == "open":
                entry[n] = (px, d)
            elif n in entry:
                basis, d0 = entry.pop(n)
                round_trips.append(((px - basis) * -shares, (d - d0).days))
        pending = []
        # ---- close: borrow, marks
        for j, n in enumerate(names):
            if np.isfinite(C[i, j]):
                last_px[n] = float(C[i, j])
        acct.accrue_borrow(last_px)
        nav = acct.nav(last_px)
        tot = dict(acct.totals)
        daily.append({"date": d, "nav": nav, "cash": acct.cash, "net": acct.market_value(last_px),
                      "gross": acct.gross(last_px), "n_positions": len(acct.positions), "pnl": nav - prev_nav,
                      **{k: tot[k] - prev_tot[k] for k in ("commission", "spread", "borrow", "dividends")}})
        day_start, prev_nav, prev_tot, hwm = prev_nav, nav, tot, max(hwm, nav)
        if i == len(dates) - 1:
            break
        # ---- signal at today's close, same code as live
        try:
            if mode == "fast":
                tab = signal_table(R_all, names, ridx[d], rv)
            else:
                rd, Ri, _ = basket_returns(store, names, kt.equity_close(d))
                tab = signal_table(Ri, names, rd.index(d), rv)
        except ValueError as e:
            skipped.append(f"{d}: no signal ({e})")
            continue
        rows = {r["ticker"]: r for r in tab.iter_rows(named=True)}
        pf = Portfolio(cash=acct.cash, positions=dict(acct.positions), prices=dict(last_px),
                       high_water_mark=hwm, day_start_nav=day_start)
        for n in names:
            r, pos = rows[n], acct.positions.get(n, 0.0)
            ok, s = r["status"] == "ok", r["s_score"]
            px = last_px.get(n)
            if px is None:
                continue
            if pos != 0:
                close = (not ok and bt.exit_on_invalid) or (ok and (s > bt.exit_long if pos > 0 else s < bt.exit_short))
                if close:
                    t = TradeTicket(n, "sell" if pos > 0 else "buy", abs(pos), px, thesis_id=THESIS,
                                    as_of=kt.equity_close(d))
                    dec = engine.check(t, pf)
                    if dec.approved:
                        pending.append((n, "close", -pos, d))
                        pf = pf.after(t)
                continue
            if not ok or -rv.entry <= s <= rv.entry:
                continue
            shares = bt.position_pct * nav / px
            if not bt.fractional:
                shares = math.floor(shares)
                if shares < 1:
                    skipped.append(f"{d} {n}: target {bt.position_pct:.1%} NAV is below one share at {px:.2f}")
                    continue
            side = "buy" if s < 0 else "sell"
            t = TradeTicket(n, side, float(shares), px, thesis_id=THESIS, as_of=kt.equity_close(d))
            dec = engine.check(t, pf)
            if dec.approved:
                pending.append((n, "open", t.signed_qty, d))
                pf = pf.after(t)
            else:
                rejections.append({"date": d, "ticker": n, "side": side, "reasons": "; ".join(dec.reasons)})

    daily_df = pl.DataFrame(daily)
    trades_df = pl.DataFrame(trades, schema={"signal_date": pl.Date, "fill_date": pl.Date, "ticker": pl.Utf8,
                                             "kind": pl.Utf8, "shares": pl.Float64, "open": pl.Float64,
                                             "half_spread": pl.Float64, "fill_price": pl.Float64,
                                             "commission": pl.Float64})
    metrics = _metrics(daily_df, trades_df, round_trips, rejections, skipped, bt)
    params = {**rv.as_dict(), **{k: v for k, v in asdict(bt).items() if k != "end"},
              **{f"cost_{k}": v for k, v in asdict(costs).items()}, "basket": basket,
              "start": (start or dates[first]).isoformat(), "end": end.isoformat()}
    rec = registry.register("pca_rv_backtest", params, dataset="prices_yf")
    n_trials = len({r["params_sha256"] for r in registry.rows() if r["name"] == "pca_rv_backtest"})
    rp = Path(results_path)
    prior = [json.loads(x) for x in rp.read_text().splitlines()] if rp.exists() else []
    daily_srs = [p["metrics"]["sharpe"] / math.sqrt(252) for p in prior] + [metrics["sharpe"] / math.sqrt(252)]
    var = float(np.var(daily_srs, ddof=1)) if len(daily_srs) >= 2 else None
    rets = _daily_returns(daily_df)
    metrics.update(n_trials=n_trials, psr=probabilistic_sharpe(rets), dsr=deflated_sharpe(rets, n_trials, var),
                   trial_id=rec["id"])
    rp.parent.mkdir(parents=True, exist_ok=True)
    with rp.open("a") as f:
        f.write(json.dumps({"trial_id": rec["id"], "params_sha256": params_hash(params), "pit": mode,
                            "metrics": metrics}, default=str) + "\n")
    return BacktestResult(daily_df, trades_df, rejections, skipped, metrics, mode)


def _daily_returns(daily: pl.DataFrame) -> np.ndarray:
    nav = daily["nav"].to_numpy()
    return nav[1:] / nav[:-1] - 1 if len(nav) > 1 else np.array([])


def _metrics(daily, trades, round_trips, rejections, skipped, bt: BTParams) -> dict:
    nav = daily["nav"].to_numpy()
    r = _daily_returns(daily)
    years = max(len(r) / 252, 1e-9)
    traded = float((trades["shares"].abs() * trades["fill_price"]).sum()) if trades.height else 0.0
    costs = float(daily["commission"].sum() + daily["spread"].sum() + daily["borrow"].sum())
    avg_nav = float(nav.mean())
    return {
        "start_nav": bt.start_nav, "end_nav": float(nav[-1]), "days": len(nav),
        "total_return": float(nav[-1] / bt.start_nav - 1),
        "ann_return": float((nav[-1] / bt.start_nav) ** (1 / years) - 1) if nav[-1] > 0 else -1.0,
        "sharpe": sharpe(r), "max_drawdown": max_drawdown(nav),
        "n_trades": trades.height, "round_trips": len(round_trips),
        "hit_rate": float(np.mean([p > 0 for p, _ in round_trips])) if round_trips else None,
        "avg_holding_days": float(np.mean([h for _, h in round_trips])) if round_trips else None,
        "turnover_ann": traded / avg_nav / years, "total_costs": costs,
        "cost_drag_ann": costs / avg_nav / years, "dividends": float(daily["dividends"].sum()),
        "avg_gross_pct": float((daily["gross"] / daily["nav"]).mean()),
        "avg_net_pct": float((daily["net"] / daily["nav"]).mean()),
        "n_rejections": len(rejections), "n_skipped": len(skipped),
    }


def holdout_eval(store: SeriesStore, names: list[str], *, reason: str, rv: RVParams, bt: BTParams, costs: CostModel,
                 limits: Limits, guard: HoldoutGuard, registry: HypothesisRegistry, results_path: str | Path,
                 basket: str = "", end: date | None = None) -> BacktestResult:
    """ONE-SHOT out-of-sample test on the locked holdout with the given (frozen) params.

    Unlocks the holdout (logged forever with `reason`), trades only from the holdout start to the
    latest data, and leaves the holdout permanently marked as burned.
    """
    guard.unlock(reason)
    last = end or raw_panel(store, names, kt.equity_close(date.today()), "close")["obs_date"].max()
    res = run_backtest(store, names, end=last, rv=rv, bt=bt, costs=costs, limits=limits, guard=guard,
                       registry=registry, results_path=results_path, start=guard.start, basket=f"{basket}|HOLDOUT")
    res.caveats.insert(0, f"HOLDOUT EVALUATION from {guard.start}: this holdout is now burned. Any further tuning "
                          "makes later results on this period in-sample.")
    return res
