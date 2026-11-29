# Yield-curve PCA: rich/cheap research module

`src/parallax/fixed_income/pca_curve.py`. Research tool, not a trading system.

## Method
1. PCA on daily **changes** in yields (levels are non-stationary). Typically 3 components
   (level, slope, curvature) explain the bulk of variance.
2. Loadings at day *t* are fit only on the trailing window ending at *t-1* (no look-ahead; enforced by a test that perturbs the future and asserts the past doesn't move).
3. Residual = the part of each tenor's move the 3 factors can't explain.
4. Cumulative residual over a lookback, z-scored against trailing history, flags rich/cheap tenors.
5. AR(1) half-life of the FULL running residual tests whether it actually mean-reverts. (A rolling
   sum of noise always looks mean-reverting, so its half-life is not evidence; fixed in Phase 5,
   see docs/FIXED_INCOME.md.)

## What the tests prove (and don't)
- Proves: variance structure recovered, orthonormal loadings, stable signs, **no look-ahead**, injected dislocations detected, half-life estimator accurate.
- Does **not** prove: that any real-world residual is tradeable.

## Limitations (read before drawing conclusions)
- **Smoothed curves.** Public constant-maturity curves are fitted/interpolated. Residuals there are largely fitting noise. Real RV needs bond-level data (on-the-run vs off-the-run), repo/financing, and DV01-neutral weights.
- **The synthetic demo mean-reverts by construction**, so its short half-lives validate the code, not an edge. A half-life under about a day looks like bid/ask-type noise.
- **Costs.** Bid/ask, carry and roll-down can exceed small residuals. Not modeled yet.
- **Instability.** Eigenvectors rotate over time; sign alignment helps but components can still drift.
- **Window/k choices are researcher degrees of freedom.** Log every combination tried (see `backtest.engine.HypothesisRegistry`) before claiming anything.
- **Scale.** At small capital this is a learning exercise.

## Data
Use public sources only (US Treasury daily par yield curve, FRED) and check their terms.
Never use data or methods from an employer.

## Run
```bash
parallax curve-pca                 # synthetic demo
parallax curve-pca path/to/curve.csv --window 250 --k 3
```

## Next steps
- Out-of-sample test of residual mean reversion on real data, with a pre-registered parameter grid.
- DV01-neutral butterfly construction and a transaction-cost model.
- Optional C++ (Eigen + pybind11) port, validated against this implementation, with an honest benchmark. At ~10 tenors NumPy is already fast, so expect no meaningful speedup.
