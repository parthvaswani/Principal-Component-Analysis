"""Deterministic execution of approved quant proposals (backtest / curve-PCA OOS). No LLM here."""
from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime
from pathlib import Path

from parallax.backtest.costs import CostModel
from parallax.backtest.engine import BTParams, run_backtest
from parallax.backtest.holdout import HoldoutGuard
from parallax.backtest.registry import HypothesisRegistry
from parallax.data import universe
from parallax.data.series_store import SeriesStore
from parallax.risk.limits import Limits
from parallax.signals.pca_rv import RVParams

KEEP = ("sharpe", "dsr", "psr", "n_trials", "total_return", "ann_return", "max_drawdown", "round_trips",
        "hit_rate", "cost_drag_ann", "trial_id")


def make_runner(data_dir: Path, state_dir: Path, config_dir: Path = Path("config")):
    def run(p: dict) -> dict:
        reg = HypothesisRegistry(state_dir / "hypotheses.jsonl")
        guard = HoldoutGuard.from_yaml(config_dir / "holdout.yaml", reg)
        store = SeriesStore(data_dir)
        if p["kind"] == "pca_rv_backtest":
            rv = replace(RVParams.from_yaml(config_dir / "signals.yaml"), window=p["window"], k=p["k"],
                         entry=p["entry"], max_half_life_days=p["max_half_life_days"], adf_crit=p["adf_crit"])
            bt = replace(BTParams.from_yaml(config_dir / "signals.yaml", p["scale"]), exit_long=p["exit_long"],
                         exit_short=p["exit_short"])
            res = run_backtest(store, universe.basket_names(p["basket"]), end=date.fromisoformat(p["end"]), rv=rv,
                               bt=bt, costs=CostModel.from_yaml(config_dir / "costs.yaml"),
                               limits=Limits.from_yaml(config_dir / "risk_limits.yaml"), guard=guard, registry=reg,
                               results_path=state_dir / "backtests.jsonl", start=date.fromisoformat(p["start"]),
                               basket=f"{p['basket']}|{p['scale']}|quant")
            return {k: res.metrics.get(k) for k in KEEP}
        if p["kind"] == "curve_pca_oos":
            import yaml

            from parallax.fixed_income.curve_oos import run_oos
            from parallax.fixed_income.data import par_wide
            tenors = yaml.safe_load((config_dir / "signals.yaml").read_text())["fixed_income"]["oos_tenors"]
            w = par_wide(store, datetime.now(UTC), tenors, date.fromisoformat(p["start"]),
                         date.fromisoformat(p["end"])).drop_nulls()
            (r,) = run_oos(w.drop("obs_date").to_numpy(), [c.removeprefix("UST_PAR_") for c in w.columns[1:]],
                           w["obs_date"].to_list(), windows=[p["window"]], k=p["k"], lookback=p["lookback"],
                           horizon=p["horizon"], guard=guard, registry=reg, dataset="treasury_par")
            return {"pooled_reversion_ic": r["pooled"]["reversion_ic"], "pooled_t": r["pooled"]["t_stat"],
                    "n_nonoverlap": r["pooled"]["n_nonoverlap"], "trial_id": r["trial_id"]}
        raise ValueError(f"unknown proposal kind {p['kind']}")
    return run
