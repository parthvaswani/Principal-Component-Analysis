"""Deterministic facts handed to agents: the ONLY numbers they may use besides cited passages."""
from __future__ import annotations

import math
from datetime import datetime
from pathlib import Path

import polars as pl

from parallax.data import universe
from parallax.data.series_store import SeriesStore


def _clean(d: dict) -> dict:
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items()
            if v is not None and not (isinstance(v, float) and not math.isfinite(v))}


def equity_facts(store: SeriesStore, ticker: str, ts: datetime, config_dir: str | Path = "config") -> dict:
    from parallax.backtest.holdout import HoldoutGuard
    from parallax.backtest.registry import HypothesisRegistry
    from parallax.signals.fundamentals import InsufficientPeers
    from parallax.signals.pca_rv import RVParams
    from parallax.signals.run import run_rv, run_valuation
    facts: dict = {}
    basket = "cybersecurity" if ticker in universe.basket("cybersecurity") else "live"
    names = universe.basket_names(basket)
    p = RVParams.from_yaml(Path(config_dir) / "signals.yaml")
    reg = HypothesisRegistry(Path("/dev/null"))                     # live mode never registers trials
    try:
        tab = run_rv(store, names, ts, p, mode="live", guard=HoldoutGuard(datetime.max.date(), reg), registry=reg,
                     frozen=p, basket=basket).table
        r = tab.filter(pl.col("ticker") == ticker).row(0, named=True)
        facts.update(pca_rv_status=r["status"], pca_rv_label=r["label"], pca_rv_s_score=r["s_score"],
                     pca_rv_half_life_days=r["half_life_days"])
    except (ValueError, IndexError):
        pass
    if basket == "cybersecurity":
        try:
            v = run_valuation(store, names, ts).filter(pl.col("ticker") == ticker).row(0, named=True)
            facts.update(ev_sales=v["ev_sales"], revenue_growth=v["revenue_growth"], fcf_margin=v["fcf_margin"],
                         op_margin=v["op_margin"], peer_premium_loo=v["loo_premium"], valuation_label=v["label"])
        except (InsufficientPeers, IndexError):
            pass
    return _clean(facts)
