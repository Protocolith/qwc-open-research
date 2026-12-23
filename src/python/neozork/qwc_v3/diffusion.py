# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""L-DIFF (the diffusion-exponent law) — the trading-vs-structure discriminator.

Var(U_T) ∝ T^{2H} (variance-time / Hurst). H is the *order parameter* of the market's
efficiency symmetry:  H≈1/2 → normal diffusion / martingale (unbroken symmetry);
H<1/2 → sub-diffusion (mean-reverting); H>1/2 → super-diffusion (persistent). Real physics
(anomalous diffusion); the honest tie to the Wick-rotated Schrödinger free propagator.
"""
from __future__ import annotations

import numpy as np

from ._numeric import ols_slope

_LAGS = (1, 2, 3, 5, 8, 13, 21, 34, 55, 89)


def diffusion_exponent(series: np.ndarray, lags: tuple[int, ...] = _LAGS) -> float | None:
    """Hurst exponent H via the variance-time method: slope of log Var(x[t+T]-x[t]) vs log T,
    divided by 2. Returns None if the series is too short for a stable fit.

    For prices, pass log-price (increments = log-returns). H≈0.5 ⇒ efficient/martingale."""
    x = np.asarray(series, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    lv, lt = [], []
    for T in lags:
        if T >= n // 20:
            break
        d = x[T:] - x[:-T]
        if len(d) > 100:
            v = float(np.var(d, ddof=1))
            if v > 0:
                lv.append(np.log(v)); lt.append(np.log(T))
    if len(lt) < 4:
        return None
    slope = ols_slope(lt, lv)
    return slope / 2.0


def diffusion_class(h: float, tol: float = 0.06) -> str:
    """Label the diffusion regime from H."""
    if h is None:
        return "undetermined"
    if abs(h - 0.5) <= tol:
        return "normal (martingale, unbroken symmetry)"
    return "sub-diffusive (mean-reverting)" if h < 0.5 else "super-diffusive (persistent)"
