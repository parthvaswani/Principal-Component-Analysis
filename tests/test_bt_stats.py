import numpy as np
import pytest

from parallax.backtest.stats import deflated_sharpe, expected_max_sharpe, max_drawdown, probabilistic_sharpe, sharpe


def test_max_drawdown():
    assert max_drawdown(np.array([100, 120, 90, 95, 130.0])) == pytest.approx(0.25)


def test_sharpe_annualised_and_flat_is_zero():
    r = np.random.default_rng(0).normal(0.001, 0.01, 5000)
    assert sharpe(r) == pytest.approx(r.mean() / r.std(ddof=1) * np.sqrt(252))
    assert sharpe(np.zeros(100)) == 0.0


def test_expected_max_sharpe_bailey_lopez_de_prado_example():
    # E[max SR] of N=100 trials with unit variance ~= 2.53 (Bailey & Lopez de Prado 2014)
    assert expected_max_sharpe(100, 1.0) == pytest.approx(2.53, abs=0.01)
    assert expected_max_sharpe(1, 1.0) == 0.0
    assert expected_max_sharpe(50, 1.0) < expected_max_sharpe(500, 1.0)


def test_psr_half_at_benchmark_and_grows_with_evidence():
    r = np.random.default_rng(1).normal(0.0008, 0.01, 2000)
    assert probabilistic_sharpe(r, sr_benchmark=r.mean() / r.std(ddof=1)) == pytest.approx(0.5, abs=1e-9)
    assert probabilistic_sharpe(r[:500]) < probabilistic_sharpe(r)


def test_dsr_penalises_more_trials_and_never_exceeds_psr():
    r = np.random.default_rng(2).normal(0.0008, 0.01, 1500)
    psr = probabilistic_sharpe(r)
    d1, d10, d100 = (deflated_sharpe(r, n) for n in (1, 10, 100))
    assert d1 == pytest.approx(psr)
    assert psr >= d10 > d100
