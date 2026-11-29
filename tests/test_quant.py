"""Quant researcher: typed menu, PM approval, caps, holdout, logged runs, verified memo."""
import json
from datetime import UTC, date, datetime

import pytest

from parallax.core.event_log import InMemoryEventLog
from parallax.research.llm import FakeLLM, SpendGuard
from parallax.research.quant import QuantCapReached, QuantLab, past_results

HOLDOUT = date(2025, 1, 1)


def prop(**kw):
    base = {"kind": "pca_rv_backtest", "basket": "cybersecurity", "scale": "large", "window": 120, "k": 2,
            "entry": 1.5, "exit_long": -0.5, "exit_short": 0.75, "max_half_life_days": 20.0, "adf_crit": -2.87,
            "lookback": 20, "horizon": 20, "start": "2012-01-01", "end": "2024-12-31",
            "rationale": "Shorter window may adapt to regime changes in a young basket."}
    return {**base, **kw}


class Runner:
    def __init__(self):
        self.ran = []

    def __call__(self, p):
        self.ran.append(p)
        return {"sharpe": 0.31, "dsr": 0.12, "n_trials": 9, "total_return": 0.042}


def lab(tmp_path, responses, monthly_cap=20):
    return QuantLab(tmp_path / "quant.jsonl", FakeLLM(responses), InMemoryEventLog(),
                    SpendGuard(tmp_path / "s.jsonl", 20, 5.0), holdout_start=HOLDOUT, batch_cap=5,
                    monthly_cap=monthly_cap)


def test_proposals_are_validated_against_the_menu(tmp_path):
    q = lab(tmp_path, [{"proposals": [prop(), prop(window=5), prop(kind="free_code"), prop(end="2025-06-30"),
                                      prop(rationale="short")]}])
    ids = q.propose(context="ctx")
    st = {p["id"]: p for p in q.all()}
    assert st[ids[0]]["status"] == "proposed"
    reasons = " ".join(st[i]["reason"] for i in ids[1:])
    assert all(st[i]["status"] == "invalid" for i in ids[1:])
    assert "window" in reasons and "holdout" in reasons and "rationale" in reasons


def test_batch_cap(tmp_path):
    q = lab(tmp_path, [{"proposals": [prop(window=100 + i) for i in range(8)]}])
    assert len(q.propose(context="ctx")) == 5


def test_nothing_runs_without_approval_and_decline_needs_reason(tmp_path):
    q, run = lab(tmp_path, [{"proposals": [prop(), prop(window=150)]}]), Runner()
    a, b = q.propose(context="ctx")
    with pytest.raises(PermissionError):
        q.run(a, run)
    with pytest.raises(ValueError):
        q.decline(b, "")
    q.decline(b, "too similar to trial #6")
    q.approve(a)
    res = q.run(a, run)
    assert res["sharpe"] == 0.31 and len(run.ran) == 1
    with pytest.raises(PermissionError):
        q.run(a, run)                                    # already run
    with pytest.raises(PermissionError):
        q.run(b, run)                                    # declined
    assert {p["id"]: p["status"] for p in q.all()} == {a: "run", b: "declined"}


def test_monthly_cap(tmp_path):
    q, run = lab(tmp_path, [{"proposals": [prop(window=100 + i) for i in range(3)]}], monthly_cap=2), Runner()
    ids = q.propose(context="ctx")
    for i in ids:
        q.approve(i)
    q.run(ids[0], run)
    q.run(ids[1], run)
    with pytest.raises(QuantCapReached):
        q.run(ids[2], run)


def test_state_is_append_only_and_survives_restart(tmp_path):
    q = lab(tmp_path, [{"proposals": [prop()]}])
    (a,) = q.propose(context="ctx")
    before = (tmp_path / "quant.jsonl").read_bytes()
    q.approve(a)
    assert (tmp_path / "quant.jsonl").read_bytes().startswith(before)
    again = QuantLab(tmp_path / "quant.jsonl", FakeLLM([]), InMemoryEventLog(), None, holdout_start=HOLDOUT)
    assert again.get(a)["status"] == "approved"


def test_memo_numbers_must_match_results(tmp_path):
    good = {"title": "Window 120", "summary": "Sharpe 0.31 and deflated Sharpe 0.12 over 9 trials: noise.",
            "observations": [], "risks": []}
    bad = {**good, "summary": "Sharpe 1.4: promising."}
    q, run = lab(tmp_path, [{"proposals": [prop()]}, good, bad]), Runner()
    (a,) = q.propose(context="ctx")
    q.approve(a)
    q.run(a, run)
    assert q.memo([a]).status == "ok"
    assert q.memo([a]).status == "rejected"


def test_past_results_exclude_holdout_runs(tmp_path):
    p = tmp_path / "bt.jsonl"
    rows = [{"trial_id": 1, "metrics": {"sharpe": 0.1}, "pit": "fast"},
            {"trial_id": 2, "metrics": {"sharpe": 2.0}, "pit": "fast"}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    reg = tmp_path / "h.jsonl"
    reg.write_text("\n".join(json.dumps({"id": i, "name": "pca_rv_backtest", "params": {"basket": b}})
                             for i, b in ((1, "live|small"), (2, "live|small|HOLDOUT"))) + "\n")
    out = past_results(p, reg)
    assert [r["trial_id"] for r in out] == [1] and "HOLDOUT" not in json.dumps(out)


def test_quant_never_imports_holdout_eval():
    import ast
    from pathlib import Path
    src = (Path(__file__).parents[1] / "src" / "parallax" / "research" / "quant.py").read_text()
    names = {a.name for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom) for a in n.names}
    assert "holdout_eval" not in names and "unlock" not in src
    assert datetime.now(UTC)                              # keep imports used


def test_runner_drives_the_deterministic_backtester_and_logs_a_trial(tmp_path):
    from pathlib import Path

    import numpy as np
    from equity_helpers import after_close, business_days, factor_market
    from test_backtest import ohlc_rows

    from parallax.backtest.registry import HypothesisRegistry
    from parallax.data import universe
    from parallax.data.series_store import SeriesStore
    from parallax.research.quant_runner import make_runner
    names = universe.basket_names("cybersecurity")
    R, _, _ = factor_market(T=260, N=len(names), seed=3)
    days = business_days(261)
    C = 50 * np.exp(np.vstack([np.zeros(len(names)), np.cumsum(R, axis=0)]))
    SeriesStore(tmp_path / "data").append("prices_yf", ohlc_rows(C, names, days), source="t",
                                          retrieved_at=after_close(days[-1]))
    run = make_runner(tmp_path / "data", tmp_path / "state", Path(__file__).parents[1] / "config")
    p = prop(window=60, start=str(days[0]), end=str(days[-1]))
    p = {**p, "start": str(days[0]), "end": str(days[-1])}
    res = run(p)
    assert {"sharpe", "dsr", "n_trials", "trial_id"} <= set(res)
    assert HypothesisRegistry(tmp_path / "state" / "hypotheses.jsonl").trials("pca_rv_backtest") == 1
