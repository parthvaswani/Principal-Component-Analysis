"""Synthetic yield curves with known factor structure, for tests and demos (no data download)."""
from __future__ import annotations

import numpy as np

TENORS_YEARS = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 20, 30])


def make_curve(T: int = 1500, noise_bp: float = 0.4, seed: int = 0) -> np.ndarray:
    """Yield levels (%, shape (T, N)) driven by level/slope/curvature factors + idiosyncratic noise."""
    rng = np.random.default_rng(seed)
    x = TENORS_YEARS
    level = np.ones_like(x)
    slope = (x - x.mean()) / np.abs(x - x.mean()).max()
    curv = slope**2 - (slope**2).mean()
    B = np.vstack([level, slope, curv]).T
    B /= np.linalg.norm(B, axis=0)
    vols = np.array([0.06, 0.03, 0.012])            # daily factor vol, in % points
    f = rng.standard_normal((T, 3)) * vols
    base = 3.0 + 0.25 * np.log1p(x)
    noise = rng.standard_normal((T, len(x))) * noise_bp / 100.0
    return base + np.cumsum(f @ B.T, axis=0) + noise
