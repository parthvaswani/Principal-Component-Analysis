"""Run signals in RESEARCH mode (holdout-guarded, logged as hypothesis trials) or LIVE mode
(latest data, parameters frozen in config/signals.yaml, output logged, no performance stats).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Literal

import polars as pl

from parallax.backtest.holdout import HoldoutGuard
from parallax.backtest.registry import HypothesisRegistry
from parallax.core.event_log import EventLog
from parallax.core.events import Event, EventType
from parallax.data.series_store import SeriesStore

from .pca_rv import RVParams, signal_table
from .returns import adjusted_closes, log_returns

Mode = Literal["live", "research"]

RV_CAVEATS = [
    "Relative value only: 'cheap vs peers' means below what the basket's common factors imply, not a fair value.",
    "Survivorship: baskets are today's names; delisted peers are missing, so history looks better than reality.",
    "Small baskets: PCA mostly finds market + sector; components beyond 2 are largely noise.",
    "No performance claims until the Phase 4 backtester (costs, borrow, trial counts) exists.",
    "Not an order. You decide and place every trade yourself.",
]


@dataclass
class RVResult:
    table: pl.DataFrame
    signal_date: date
    window_start: date
    window_end: date
    mode: Mode
    params: RVParams
    caveats: list[str] = field(default_factory=lambda: list(RV_CAVEATS))


def run_rv(store: SeriesStore, names: list[str], as_of: datetime, params: RVParams, *, mode: Mode,
           guard: HoldoutGuard, registry: HypothesisRegistry, frozen: RVParams,
           log: EventLog | None = None, basket: str = "") -> RVResult:
    if mode == "live" and params != frozen:
        raise ValueError("live mode requires the frozen params in config/signals.yaml; "
                         "try other params in research mode (logged as a trial)")
    wide = adjusted_closes(store, names, as_of)
    dates, R = log_returns(wide, names)
    if len(dates) < params.window:
        raise ValueError(f"only {len(dates)} return days known by {as_of}; window is {params.window}")
    t = len(dates) - 1
    window_dates = dates[t - params.window + 1:t + 1]
    window_with_base = wide["obs_date"].to_list()[t - params.window + 1:t + 2]
    if mode == "research":
        guard.assert_research_safe(window_with_base)
    table = signal_table(R, names, t, params)
    res = RVResult(table, dates[t], window_dates[0], window_dates[-1], mode, params)
    if mode == "research":
        registry.register("pca_rv", {**params.as_dict(), "basket": basket, "as_of": dates[t].isoformat()},
                          dataset="prices_yf")
    elif log is not None:
        now = datetime.now(UTC)
        log.append(Event(type=EventType.SIGNAL_COMPUTED, event_time=now, known_time=now, source="signals.pca_rv",
                         payload={"mode": mode, "basket": basket, "signal_date": dates[t].isoformat(),
                                  "params": params.as_dict(), "rows": table.to_dicts()}))
    return res


VALUATION_CAVEATS = [
    "Descriptive peer comparison, not a fair value: ~13 names, trailing reported figures, no estimates.",
    "Robust regression of log(EV/Sales) on revenue growth and FCF margin; premium shown leave-one-out.",
    "XBRL tags vary by company; names with missing tags are listed with the reason, not dropped silently.",
    "Foreign filers (20-F/6-K) have little XBRL and usually drop out.",
]


def run_valuation(store: SeriesStore, names: list[str], as_of: datetime, min_peers: int = 6) -> pl.DataFrame:
    """Peer valuation using XBRL facts, raw closes and splits KNOWN at as_of."""
    from parallax.data.sources.prices import BARS

    from .fundamentals import company_metrics, valuation_table

    facts = store.as_of("xbrl", as_of)
    acts = store.as_of("corp_actions", as_of)
    metrics = []
    for n in names:
        px = store.as_of(BARS, as_of, [f"{n}|close"])
        if px.is_empty():
            metrics.append({"ticker": n, "status": "missing price"})
            continue
        last = px.sort("obs_date").row(-1, named=True)
        sp = acts.filter(pl.col("series") == f"{n}|split")
        splits = [(r["obs_date"], r["value"]) for r in sp.iter_rows(named=True)]
        metrics.append(company_metrics(facts, n, last["value"], last["obs_date"], splits))
    return valuation_table(metrics, min_peers=min_peers)
