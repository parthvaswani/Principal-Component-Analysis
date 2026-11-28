from datetime import date
from pathlib import Path

import pytest

from parallax.backtest.holdout import HoldoutGuard, HoldoutViolation
from parallax.backtest.registry import HypothesisRegistry

CFG = Path(__file__).parents[1] / "config" / "holdout.yaml"


def _guard(tmp_path, start=date(2025, 1, 1)):
    return HoldoutGuard(start=start, registry=HypothesisRegistry(tmp_path / "h.jsonl"))


def test_loads_from_repo_config(tmp_path):
    g = HoldoutGuard.from_yaml(CFG, HypothesisRegistry(tmp_path / "h.jsonl"))
    assert isinstance(g.start, date)


def test_pre_holdout_dates_pass(tmp_path):
    _guard(tmp_path).assert_research_safe([date(2024, 6, 1), date(2024, 12, 31)])


def test_holdout_dates_raise(tmp_path):
    with pytest.raises(HoldoutViolation):
        _guard(tmp_path).assert_research_safe([date(2024, 12, 31), date(2025, 1, 1)])


def test_cutoff_index(tmp_path):
    ds = [date(2024, 12, 30), date(2024, 12, 31), date(2025, 1, 2), date(2025, 1, 3)]
    assert _guard(tmp_path).cutoff_index(ds) == 2


def test_unlock_needs_reason_and_is_logged_forever(tmp_path):
    g = _guard(tmp_path)
    with pytest.raises(ValueError):
        g.unlock("  ")
    assert not g.burned
    g.unlock("final OOS test of curve_pca window=250 k=3")
    g.assert_research_safe([date(2025, 6, 1)])                # allowed after unlock
    assert g.burned
    # a fresh guard on the same registry still knows the holdout has been looked at
    g2 = HoldoutGuard(start=g.start, registry=HypothesisRegistry(tmp_path / "h.jsonl"))
    assert g2.burned
    with pytest.raises(HoldoutViolation):                     # but each session must unlock explicitly
        g2.assert_research_safe([date(2025, 6, 1)])
