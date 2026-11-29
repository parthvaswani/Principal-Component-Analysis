from datetime import date, timedelta

import numpy as np
import pytest

from parallax.backtest.holdout import HoldoutGuard, HoldoutViolation
from parallax.backtest.registry import HypothesisRegistry
from parallax.fixed_income.curve_oos import evaluate, run_oos
from parallax.fixed_income.synthetic import make_curve

TEN = [f"T{i}" for i in range(10)]


def _dates(n):
    return [date(2005, 1, 3) + timedelta(days=i) for i in range(n)]


def test_mean_reverting_residuals_show_reversion():
    y = make_curve(T=1200, noise_bp=1.0, seed=1)               # iid level noise: reverts by construction
    res = evaluate(y, TEN, window=250, k=3, lookback=20, horizon=20)
    assert res["pooled"]["reversion_ic"] > 0.2 and res["pooled"]["t_stat"] > 3


def test_random_walk_residual_shows_no_reversion():
    ics = []
    for s in range(5):
        y = make_curve(T=1200, noise_bp=0.0, seed=10 + s)
        y += np.cumsum(np.random.default_rng(50 + s).standard_normal(y.shape) * 0.01, axis=0)
        ics.append(evaluate(y, TEN, window=250, k=3, lookback=20, horizon=20)["pooled"]["reversion_ic"])
    assert abs(float(np.mean(ics))) < 0.1


def test_evaluation_ignores_future_beyond_horizon():
    y = make_curve(T=1000, seed=2)
    a = evaluate(y[:800], TEN, window=250, k=3, lookback=20, horizon=20)
    y2 = y.copy()
    y2[800:] += 5.0
    b = evaluate(y2[:800], TEN, window=250, k=3, lookback=20, horizon=20)
    assert a == b


def test_run_oos_logs_trials_and_respects_holdout(tmp_path):
    y = make_curve(T=900, seed=3)
    d = _dates(900)
    reg = HypothesisRegistry(tmp_path / "h.jsonl")
    with pytest.raises(HoldoutViolation):
        run_oos(y, TEN, d, windows=[120], k=3, lookback=20, horizon=20, guard=HoldoutGuard(d[500], reg), registry=reg)
    out = run_oos(y, TEN, d, windows=[120, 250], k=3, lookback=20, horizon=20,
                  guard=HoldoutGuard(date(2030, 1, 1), reg), registry=reg)
    assert reg.trials("curve_pca_oos") == 2 and len(out) == 2
    assert all("caveats" in o and o["caveats"] for o in out)
