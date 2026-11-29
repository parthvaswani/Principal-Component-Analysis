from dataclasses import replace
from datetime import date, timedelta

import numpy as np
import polars as pl
import pytest
from equity_helpers import after_close, business_days, factor_market, price_rows, prices_from_returns, tickers

from parallax.backtest.holdout import HoldoutGuard, HoldoutViolation
from parallax.backtest.registry import HypothesisRegistry
from parallax.core.event_log import InMemoryEventLog
from parallax.core.events import EventType
from parallax.data import known_time as kt
from parallax.data.series_store import SeriesStore
from parallax.signals.pca_rv import RVParams, ou_fit, pca_factors, signal_table
from parallax.signals.run import run_rv

P = RVParams(window=252, k=2, entry=1.25, max_half_life_days=30.0)


# ---------------------------------------------------------------- math
def test_pca_factors_capture_common_moves():
    R, _, _ = factor_market(T=400, N=15, idio_vol=0.004)
    res = pca_factors(R[-252:], k=2)
    assert res.factors.shape == (252, 2) and res.eigvecs.shape == (15, 2)
    assert res.explained[0] > res.explained[1] > 0 and res.explained.sum() > 0.6


def test_ou_fit_recovers_known_half_life():
    rng = np.random.default_rng(1)
    x = np.zeros(5000)
    for t in range(1, 5000):
        x[t] = 0.9 * x[t - 1] + rng.standard_normal()
    fit = ou_fit(x)
    assert fit.mean_reverting and abs(fit.half_life_days - np.log(2) / -np.log(0.9)) < 1.0


def test_injected_dislocation_is_flagged_cheap():
    R, _, _ = factor_market(T=400, N=12, seed=3)
    before = signal_table(R, tickers(12), t=399, params=P)
    name = before.filter(pl.col("status") == "ok")["ticker"][0]   # shock a name that passes the filter
    j = tickers(12).index(name)
    R[-1, j] -= 0.08                                        # it drops 8% on its own
    tab = signal_table(R, tickers(12), t=399, params=P)
    row = tab.filter(pl.col("ticker") == name).row(0, named=True)
    assert row["s_score"] < -P.entry and row["label"] == "cheap vs peers"
    assert row["s_score"] == tab.filter(pl.col("status") == "ok")["s_score"].min()


def test_rich_dislocation_is_flagged_rich():
    R, _, _ = factor_market(T=400, N=12, seed=3)
    R[-1, 7] += 0.08
    tab = signal_table(R, tickers(12), t=399, params=P)
    assert tab.filter(pl.col("ticker") == "S07")["label"].item() == "rich vs peers"


def test_insufficient_history_is_excluded_not_filled():
    R, _, _ = factor_market(T=400, N=12, seed=4)
    R[:300, 2] = np.nan                                     # S02 listed recently
    tab = signal_table(R, tickers(12), t=399, params=P)
    row = tab.filter(pl.col("ticker") == "S02").row(0, named=True)
    assert row["status"] == "insufficient history" and row["s_score"] is None
    others = tab.filter(pl.col("ticker") != "S02")
    assert others.height == 11 and (others["status"] != "insufficient history").all()


def test_labels_never_say_buy_or_sell():
    R, _, _ = factor_market(T=400, N=12, seed=5)
    R[-1, 0] -= 0.1
    labels = " ".join(signal_table(R, tickers(12), t=399, params=P)["label"].to_list()).lower()
    assert "buy" not in labels and "sell" not in labels and "short" not in labels


def test_deterministic():
    R, _, _ = factor_market(T=400, N=12, seed=6)
    assert signal_table(R, tickers(12), 399, P).equals(signal_table(R, tickers(12), 399, P))


def test_future_returns_cannot_change_signal():
    R, _, _ = factor_market(T=500, N=12, seed=7)
    base = signal_table(R, tickers(12), t=399, params=P)
    R2 = R.copy()
    R2[400:] += np.random.default_rng(9).standard_normal(R2[400:].shape) * 0.05
    assert signal_table(R2, tickers(12), t=399, params=P).equals(base)


def test_window_requires_enough_rows():
    R, _, _ = factor_market(T=300, N=12)
    with pytest.raises(ValueError):
        signal_table(R, tickers(12), t=100, params=P)


# ---------------------------------------------------------------- pipeline through the PIT store
def _store(tmp_path, T=420, N=10, seed=11, split=None):
    R, _, _ = factor_market(T=T, N=N, seed=seed)
    days = business_days(T + 1)
    Pm = prices_from_returns(R)
    names = tickers(N)
    store = SeriesStore(tmp_path)
    if split:                                               # (name index, day index, ratio): raw prints fall
        j, i, ratio = split
        Pm[i:, j] /= ratio
        store.append("corp_actions", pl.DataFrame({
            "series": [f"{names[j]}|split"], "obs_date": [days[i]], "value": [float(ratio)],
            "known_time": [kt.corporate_action(days[i])]}), source="t", retrieved_at=after_close(days[-1]))
    store.append("prices_yf", price_rows(Pm, names, days), source="t", retrieved_at=after_close(days[-1]))
    return store, names, days, R


def _guard(tmp_path, start=date(2030, 1, 1)):
    return HoldoutGuard(start, HypothesisRegistry(tmp_path / "h.jsonl"))


def test_pipeline_future_perturbation_through_store(tmp_path):
    store, names, days, _ = _store(tmp_path)
    t = after_close(days[350])
    g = _guard(tmp_path)
    base = run_rv(store, names, t, P, mode="research", guard=g, registry=g.registry, frozen=P).table
    later = [(f"{n}|close", days[-1] + timedelta(days=k), 1.0 + k, kt.equity_close(days[-1] + timedelta(days=k)))
             for n in names for k in range(1, 5)]
    store.append("prices_yf", pl.DataFrame(later, schema=["series", "obs_date", "value", "known_time"], orient="row"),
                 source="t", retrieved_at=after_close(days[-1] + timedelta(days=5)))
    store.append("prices_yf", pl.DataFrame({"series": [f"{names[0]}|close"], "obs_date": [days[300]],
                                            "value": [999.0], "known_time": [after_close(days[-1])]}),
                 source="t", retrieved_at=after_close(days[-1]))              # revision learned later
    store.append("corp_actions", pl.DataFrame({"series": [f"{names[1]}|split"], "obs_date": [days[400]],
                                               "value": [3.0], "known_time": [kt.corporate_action(days[400])]}),
                 source="t", retrieved_at=after_close(days[-1]))
    again = run_rv(store, names, t, P, mode="research", guard=g, registry=g.registry, frozen=P).table
    assert again.equals(base)


def test_pipeline_split_inside_window_is_not_a_crash(tmp_path):
    store, names, days, _ = _store(tmp_path, split=(3, 380, 2.0))
    g = _guard(tmp_path)
    tab = run_rv(store, names, after_close(days[400]), P, mode="research", guard=g, registry=g.registry,
                 frozen=P).table
    row = tab.filter(pl.col("ticker") == names[3]).row(0, named=True)
    assert row["status"] == "ok" and abs(row["s_score"]) < 4                  # no fake -50% day


def test_research_mode_logs_trial_and_respects_holdout(tmp_path):
    store, names, days, _ = _store(tmp_path)
    reg = HypothesisRegistry(tmp_path / "h.jsonl")
    g = HoldoutGuard(days[330], reg)
    with pytest.raises(HoldoutViolation):
        run_rv(store, names, after_close(days[350]), P, mode="research", guard=g, registry=reg, frozen=P)
    run_rv(store, names, after_close(days[320]), P, mode="research", guard=g, registry=reg, frozen=P, basket="syn")
    assert reg.trials("pca_rv") == 1 and reg.rows()[-1]["params"]["basket"] == "syn"


def test_live_mode_needs_frozen_params_and_logs_output(tmp_path):
    store, names, days, _ = _store(tmp_path)
    reg = HypothesisRegistry(tmp_path / "h.jsonl")
    g = HoldoutGuard(days[100], reg)                        # holdout long past: live still allowed
    log = InMemoryEventLog()
    with pytest.raises(ValueError, match="frozen"):
        run_rv(store, names, after_close(days[-1]), replace(P, k=3), mode="live", guard=g, registry=reg,
               frozen=P, log=log)
    res = run_rv(store, names, after_close(days[-1]), P, mode="live", guard=g, registry=reg, frozen=P, log=log)
    assert res.signal_date == days[-1] and reg.count() == 0                  # live runs are not new trials
    (ev,) = log.replay(types=[EventType.SIGNAL_COMPUTED])
    assert ev.payload["mode"] == "live" and len(ev.payload["rows"]) == len(names)
    assert res.caveats and any("survivorship" in c.lower() for c in res.caveats)


def test_frozen_params_load_from_config():
    from pathlib import Path
    p = RVParams.from_yaml(Path(__file__).parents[1] / "config" / "signals.yaml")
    assert p == RVParams(window=252, k=2, entry=1.25, max_half_life_days=30.0)


def test_mean_reversion_filter_false_positive_rate_on_random_walks():
    """Across many random walks, few may pass the full filter (half-life AND Dickey-Fuller)."""
    passed = 0
    for s in range(500):
        f = ou_fit(np.cumsum(np.random.default_rng(1000 + s).standard_normal(252)))
        passed += f.mean_reverting and f.half_life_days <= P.max_half_life_days and f.adf_t < P.adf_crit
    assert passed / 500 <= 0.08


def test_mean_reversion_filter_power_on_true_ou():
    hits = 0
    for s in range(300):
        rng, x = np.random.default_rng(5000 + s), np.zeros(252)
        for t in range(1, 252):
            x[t] = 0.9 * x[t - 1] + rng.standard_normal()
        f = ou_fit(x)
        hits += f.mean_reverting and f.half_life_days <= P.max_half_life_days and f.adf_t < P.adf_crit
    assert hits / 300 >= 0.9


def test_basket_returns_match_back_adjusted_price_returns(tmp_path):
    from parallax.signals.returns import adjusted_closes, basket_returns, log_returns
    store, names, days, _ = _store(tmp_path, split=(3, 380, 2.0))
    store.append("corp_actions", pl.DataFrame({"series": [f"{names[5]}|div"], "obs_date": [days[300]],
                                               "value": [0.4], "known_time": [kt.corporate_action(days[300])]}),
                 source="t", retrieved_at=after_close(days[-1]))
    ts = after_close(days[-1])
    d1, R1, _ = basket_returns(store, names, ts)
    d2, R2 = log_returns(adjusted_closes(store, names, ts), names)
    assert d1 == d2 and np.allclose(R1, R2, atol=1e-12, equal_nan=True)
