import numpy as np

from parallax.fixed_income.pca_curve import (
    cumulative_residual,
    fit_pca,
    half_life,
    rich_cheap,
    rolling_residuals,
    zscore,
)
from parallax.fixed_income.synthetic import TENORS_YEARS, make_curve


def test_three_factors_explain_most_variance():
    y = make_curve(T=800)
    fit = fit_pca(np.diff(y, axis=0), k=3)
    assert fit.explained_ratio.sum() > 0.95
    assert fit.explained_ratio[0] > fit.explained_ratio[1] > fit.explained_ratio[2]


def test_pc1_is_level_like_with_positive_loadings():
    fit = fit_pca(np.diff(make_curve(T=800), axis=0), k=3)
    assert (fit.loadings[:, 0] > 0).all()


def test_loadings_are_orthonormal():
    L = fit_pca(np.diff(make_curve(T=800), axis=0), k=3).loadings
    assert np.allclose(L.T @ L, np.eye(3), atol=1e-8)


def test_signs_stay_aligned_across_windows():
    y = make_curve(T=900)
    ch = np.diff(y, axis=0)
    prev, flips = None, 0
    for i in range(250, 600, 25):
        fit = fit_pca(ch[i - 250:i], 3, prev)
        if prev is not None:
            flips += int(any(float(fit.loadings[:, j] @ prev[:, j]) < 0 for j in range(3)))
        prev = fit.loadings
    assert flips == 0


def test_no_lookahead_future_data_cannot_change_past_residuals():
    """The strongest guarantee in the module: perturb the future, the past must not move."""
    y = make_curve(T=700)
    cut = 500
    base = rolling_residuals(y, window=200, k=3)
    y2 = y.copy()
    y2[cut:] += np.random.default_rng(1).standard_normal(y2[cut:].shape)   # wreck the future
    perturbed = rolling_residuals(y2, window=200, k=3)
    assert np.array_equal(np.isnan(base[:cut]), np.isnan(perturbed[:cut]))
    assert np.allclose(base[:cut], perturbed[:cut], equal_nan=True)


def test_injected_dislocation_shows_up_in_residual():
    y = make_curve(T=600, noise_bp=0.0)
    t, j = 500, 5                      # 5y point jumps 10bp on its own
    y[t:, j] += 0.10
    resid = rolling_residuals(y, window=250, k=3)
    assert abs(resid[t, j]) > 5 * np.nanstd(resid[260:t, j])
    assert abs(resid[t, j]) == np.abs(resid[t]).max()


def test_half_life_recovers_known_ar1():
    rng = np.random.default_rng(3)
    phi, n = 0.9, 20000
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + rng.standard_normal()
    assert abs(half_life(x) - np.log(0.5) / np.log(phi)) < 1.0


def test_half_life_is_long_for_random_walk():
    rw = np.cumsum(np.random.default_rng(4).standard_normal(5000))
    assert half_life(rw) > 200      # no meaningful mean reversion (inf or very large)


def test_zscore_uses_only_past():
    s = np.random.default_rng(5).standard_normal((400, 2))
    z1 = zscore(s, 100)
    s2 = s.copy(); s2[300:] += 50
    z2 = zscore(s2, 100)
    assert np.allclose(z1[:300], z2[:300], equal_nan=True)


def test_rich_cheap_flags_extremes_only():
    out = rich_cheap(np.array([0.3, 2.5, -2.2, np.nan]), ["2y", "5y", "10y", "30y"], 2.0)
    assert set(out) == {"5y", "10y"} and out["5y"].startswith("cheap") and out["10y"].startswith("rich")


def test_pipeline_end_to_end_shapes():
    y = make_curve(T=700)
    r = rolling_residuals(y, window=200, k=3)
    c = cumulative_residual(r, 20)
    z = zscore(c, 150)
    assert r.shape == c.shape == z.shape == y.shape
    assert not np.isnan(z[-1]).any() and len(TENORS_YEARS) == y.shape[1]
