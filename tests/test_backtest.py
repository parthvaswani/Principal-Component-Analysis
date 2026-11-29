"""Backtest engine: point-in-time, next-open fills, same RiskEngine, honest accounting."""
from dataclasses import replace
from datetime import date

import numpy as np
import polars as pl
import pytest
from equity_helpers import after_close, business_days, factor_market, tickers

from parallax.backtest.costs import CostModel
from parallax.backtest.engine import BTParams, run_backtest
from parallax.backtest.holdout import HoldoutGuard, HoldoutViolation
from parallax.backtest.registry import HypothesisRegistry
from parallax.data import known_time as kt
from parallax.data.series_store import SeriesStore
from parallax.risk.limits import Limits
from parallax.signals.pca_rv import RVParams

RV = RVParams(window=60, k=2, entry=1.25, max_half_life_days=30.0)
BT = BTParams(exit_long=-0.5, exit_short=0.75, exit_on_invalid=True, position_pct=0.025, start_nav=1_000_000.0,
              fractional=True)
FREE = CostModel(0.0, 0.0, 1.0, 0.0, 20, 0.0, {})
REAL = CostModel(0.005, 1.0, 0.01, 2.0, 20, 0.005, {})
LIMITS = Limits(max_single_name_pct=0.08, max_gross_pct=1.5, max_net_pct_abs=0.5, max_daily_loss_pct=0.05,
                dd_soft_pct=0.2, dd_hard_pct=0.3, soft_gross_multiplier=0.5, red_team_required_above_pct=0.03,
                max_adv_participation=1.0)


def ohlc_rows(C, names, days, seed=0):
    rng = np.random.default_rng(seed)
    OP = np.vstack([C[0], C[:-1]]) * np.exp(rng.standard_normal(C.shape) * 0.002)
    H = np.maximum(OP, C) * (1 + rng.uniform(0, 0.01, C.shape))
    L = np.minimum(OP, C) * (1 - rng.uniform(0, 0.01, C.shape))
    rows = []
    for fld, M in (("open", OP), ("high", H), ("low", L), ("close", C)):
        for i, d in enumerate(days):
            for j, n in enumerate(names):
                rows.append((f"{n}|{fld}", d, float(M[i, j]), kt.equity_close(d)))
    return pl.DataFrame(rows, schema={"series": pl.Utf8, "obs_date": pl.Date, "value": pl.Float64,
                                      "known_time": pl.Datetime("us", "UTC")}, orient="row")


def make_store(tmp_path, T=200, N=10, seed=0, phi=0.85, idio=0.02, p0=50.0, split=None, div=None):
    R, _, _ = factor_market(T=T, N=N, seed=seed, phi=phi, idio_vol=idio)
    days, names = business_days(T + 1), tickers(N)
    C = p0 * np.exp(np.vstack([np.zeros(N), np.cumsum(R, axis=0)]))
    s = SeriesStore(tmp_path / "data")
    acts = []
    if split:
        j, i, ratio = split
        C[i:, j] /= ratio
        acts.append((f"{names[j]}|split", days[i], float(ratio), kt.corporate_action(days[i])))
    if div:
        j, i, amt = div
        C[:i, j] *= 1.0                    # raw prices; the dividend only changes cash flows
        acts.append((f"{names[j]}|div", days[i], float(amt), kt.corporate_action(days[i])))
    if acts:
        s.append("corp_actions", pl.DataFrame(acts, schema=["series", "obs_date", "value", "known_time"], orient="row"),
                 source="t", retrieved_at=after_close(days[-1]))
    s.append("prices_yf", ohlc_rows(C, names, days, seed), source="t", retrieved_at=after_close(days[-1]))
    return s, names, days


def ctx(tmp_path, start=date(2030, 1, 1)):
    reg = HypothesisRegistry(tmp_path / "h.jsonl")
    return dict(guard=HoldoutGuard(start, reg), registry=reg)


def bt(store, names, end, tmp_path, rv=RV, b=BT, costs=FREE, limits=LIMITS, **kw):
    return run_backtest(store, names, end=end, rv=rv, bt=b, costs=costs, limits=limits,
                        results_path=tmp_path / "bt.jsonl", **{**ctx(tmp_path), **kw})


# ---------------------------------------------------------------- point-in-time
def test_fast_path_equals_strict_point_in_time_path(tmp_path):
    s, names, days = make_store(tmp_path, T=140, split=(2, 100, 2.0), div=(3, 110, 0.5))
    fast = bt(s, names, days[-1], tmp_path, pit="fast")
    strict = bt(s, names, days[-1], tmp_path, pit="strict")
    assert fast.pit_mode == "fast" and strict.pit_mode == "strict"
    assert fast.daily.equals(strict.daily) and fast.trades.equals(strict.trades)


def test_auto_switches_to_strict_when_prices_were_revised(tmp_path):
    s, names, days = make_store(tmp_path, T=140)
    s.append("prices_yf", pl.DataFrame({"series": [f"{names[0]}|close"], "obs_date": [days[90]], "value": [1.0],
                                        "known_time": [after_close(days[-1])]}), source="t",
             retrieved_at=after_close(days[-1]))
    assert bt(s, names, days[-1], tmp_path).pit_mode == "strict"


def test_future_perturbation_leaves_the_past_unchanged(tmp_path):
    s, names, days = make_store(tmp_path, T=200, seed=3)
    cut = days[150]
    base = bt(s, names, days[-1], tmp_path)
    later = s.history("prices_yf").filter(pl.col("obs_date") > cut).with_columns(
        (pl.col("value") * 1.7).alias("value"), pl.lit(after_close(days[-1])).cast(pl.Datetime("us", "UTC"))
        .alias("known_time"))
    s.append("prices_yf", later.select("series", "obs_date", "value", "known_time"), source="t",
             retrieved_at=after_close(days[-1]))
    again = bt(s, names, days[-1], tmp_path, pit="strict")
    assert again.daily.filter(pl.col("date") <= cut).equals(base.daily.filter(pl.col("date") <= cut))


# ---------------------------------------------------------------- execution
def test_fills_happen_at_the_next_open_never_the_signal_close(tmp_path):
    s, names, days = make_store(tmp_path, T=200, seed=4)
    res = bt(s, names, days[-1], tmp_path, costs=REAL)
    assert res.trades.height > 0
    nxt = {d: days[i + 1] for i, d in enumerate(days[:-1])}
    for t in res.trades.iter_rows(named=True):
        assert t["fill_date"] == nxt[t["signal_date"]]
        side = 1 if t["shares"] > 0 else -1
        assert t["fill_price"] == pytest.approx(t["open"] * (1 + side * t["half_spread"]))


def test_whole_shares_skip_positions_smaller_than_one_share(tmp_path):
    s, names, days = make_store(tmp_path, T=200, seed=4, p0=5000.0)           # 2.5% of $15k << one share
    small = replace(BT, start_nav=15_000.0, fractional=False)
    res = bt(s, names, days[-1], tmp_path, b=small, costs=REAL)
    assert res.trades.height == 0 and any("one share" in r for r in res.skipped)
    assert bt(s, names, days[-1], tmp_path, b=replace(small, fractional=True)).trades.height > 0


def test_risk_engine_rejections_are_logged(tmp_path):
    s, names, days = make_store(tmp_path, T=200, seed=4)
    tight = replace(LIMITS, max_gross_pct=0.03)                                # room for one position
    res = bt(s, names, days[-1], tmp_path, limits=tight)
    assert any("gross limit" in r["reasons"] for r in res.rejections)
    assert res.daily["gross"].max() <= 0.03 * res.daily["nav"].max() * 1.5


# ---------------------------------------------------------------- accounting
def test_accounting_identity_every_day(tmp_path):
    s, names, days = make_store(tmp_path, T=200, seed=5, split=(1, 150, 3.0), div=(4, 160, 0.4))
    res = bt(s, names, days[-1], tmp_path, costs=REAL)
    d = res.daily
    assert np.allclose(d["nav"], d["cash"] + d["net"])
    total_costs = d["commission"].sum() + d["spread"].sum() + d["borrow"].sum()
    assert total_costs == pytest.approx(res.metrics["total_costs"])
    assert d["nav"][-1] - BT.start_nav == pytest.approx(d["pnl"].sum())


def test_no_signals_means_no_trades_and_flat_nav(tmp_path):
    s, names, days = make_store(tmp_path, T=160, seed=6)
    res = bt(s, names, days[-1], tmp_path, rv=replace(RV, entry=1e9), costs=REAL)
    assert res.trades.height == 0 and (res.daily["nav"] == BT.start_nav).all()


# ---------------------------------------------------------------- sanity in both directions
def test_mean_reverting_market_pays_gross_and_huge_costs_destroy_it(tmp_path):
    gross = []
    for seed in range(3):
        s, names, days = make_store(tmp_path / str(seed), T=260, seed=seed, phi=0.8, idio=0.03)
        gross.append(bt(s, names, days[-1], tmp_path / str(seed)).daily["pnl"].sum())
    assert sum(g > 0 for g in gross) >= 2
    s, names, days = make_store(tmp_path / "c", T=260, seed=0, phi=0.8, idio=0.03)
    costly = replace(FREE, half_spread_floor_bps=300.0)
    assert bt(s, names, days[-1], tmp_path / "c", costs=costly).daily["pnl"].sum() < 0


def test_random_walk_market_has_no_systematic_edge(tmp_path):
    srs = []
    for seed in range(6):
        s, names, days = make_store(tmp_path / str(seed), T=260, seed=100 + seed, phi=1.0, idio=0.02)
        srs.append(bt(s, names, days[-1], tmp_path / str(seed)).metrics["sharpe"])
    assert abs(float(np.mean(srs))) < 0.75


# ---------------------------------------------------------------- governance
def test_holdout_and_trial_logging(tmp_path):
    s, names, days = make_store(tmp_path, T=140)
    reg = HypothesisRegistry(tmp_path / "h.jsonl")
    with pytest.raises(HoldoutViolation):
        run_backtest(s, names, end=days[-1], rv=RV, bt=BT, costs=FREE, limits=LIMITS,
                     guard=HoldoutGuard(days[120], reg), registry=reg, results_path=tmp_path / "bt.jsonl")
    res = run_backtest(s, names, end=days[-1], rv=RV, bt=BT, costs=FREE, limits=LIMITS,
                       guard=HoldoutGuard(date(2030, 1, 1), reg), registry=reg, results_path=tmp_path / "bt.jsonl",
                       basket="syn")
    assert reg.trials("pca_rv_backtest") == 1
    assert res.metrics["n_trials"] >= 1 and 0 <= res.metrics["dsr"] <= 1
    assert (tmp_path / "bt.jsonl").read_text().count("\n") == 1
    assert res.caveats and any("survivorship" in c.lower() for c in res.caveats)


def test_deterministic(tmp_path):
    s, names, days = make_store(tmp_path, T=160, seed=7)
    a, b = bt(s, names, days[-1], tmp_path), bt(s, names, days[-1], tmp_path)
    assert a.daily.equals(b.daily) and a.trades.equals(b.trades)


def test_params_load_from_repo_config():
    from pathlib import Path
    p = BTParams.from_yaml(Path(__file__).parents[1] / "config" / "signals.yaml", "small")
    assert p.start_nav == 15_000 and p.fractional is False and p.position_pct == 0.025
    assert p.exit_long == -0.5 and p.exit_short == 0.75 and p.end == date(2024, 12, 31)


def test_holdout_eval_is_one_shot_and_burns(tmp_path):
    from parallax.backtest.engine import holdout_eval
    s, names, days = make_store(tmp_path, T=200)
    reg = HypothesisRegistry(tmp_path / "h.jsonl")
    g = HoldoutGuard(days[150], reg)
    kw = dict(rv=RV, bt=BT, costs=FREE, limits=LIMITS, guard=g, registry=reg, results_path=tmp_path / "bt.jsonl",
              end=days[-1])
    with pytest.raises(ValueError):
        holdout_eval(s, names, reason=" ", **kw)
    assert not g.burned
    res = holdout_eval(s, names, reason="final OOS test of frozen pca_rv", **kw)
    assert g.burned and res.daily["date"].min() >= days[150]
    assert "burned" in res.caveats[0]
    assert HoldoutGuard(days[150], HypothesisRegistry(tmp_path / "h.jsonl")).burned
