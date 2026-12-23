# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""L-ENTROPY & L-EVT — the information/tail laws of F.

L-ENTROPY: the differential entropy of the T-horizon displacement grows with T — the
"evaporation" of predictability (the information-theoretic face of the Θ / Schrödinger laws;
the honest bridge to black-hole thermodynamics is *entropy production*, not literal horizons).
For a self-similar (efficient / near-Gaussian) process the entropy-production rate equals the
diffusion exponent H — a cross-validation of L-DIFF via an independent estimator.

L-EVT: the Hill tail index α of the increments — the parametric form of the "dark fraction".
α < 4 ⇒ infinite kurtosis (the Gaussian standard model is fundamentally wrong in the tails).
"""
from __future__ import annotations

import math

import numpy as np

from ._numeric import ols_slope


def differential_entropy(samples: np.ndarray) -> float:
    """Vasicek m-spacing estimator of the differential (Shannon) entropy of a 1-D sample."""
    x = np.sort(np.asarray(samples, float)); x = x[np.isfinite(x)]
    n = len(x)
    if n < 20:
        return float("nan")
    m = max(2, int(round(math.sqrt(n))))
    xp = np.concatenate([np.full(m, x[0]), x, np.full(m, x[-1])])
    d = xp[2 * m:] - xp[:-2 * m]
    d = d[d > 0]
    if len(d) == 0:
        return float("nan")
    return float(np.mean(np.log(n / (2 * m) * d)))


def entropy_production_rate(series: np.ndarray, lags=(1, 2, 4, 8, 16, 32, 64)) -> float | None:
    """dH_e/d(log T): the rate at which the T-horizon distribution's entropy grows. Equals the
    diffusion exponent H for a self-similar process; the divergence from H flags non-self-similar
    structure."""
    x = np.asarray(series, float); x = x[np.isfinite(x)]
    lt, he = [], []
    for T in lags:
        if T >= len(x) // 20:
            break
        d = x[T:] - x[:-T]
        if len(d) > 500:
            h = differential_entropy(d)
            if math.isfinite(h):
                he.append(h); lt.append(math.log(T))
    if len(lt) < 4:
        return None
    return ols_slope(lt, he)


def hill_tail_index(increments: np.ndarray, frac: float = 0.05) -> float | None:
    """Hill estimator of the tail index α of |increments| (top `frac`). α<4 ⇒ infinite kurtosis;
    Gaussian ⇒ α large. The parametric 'dark fraction'."""
    a = np.sort(np.abs(np.asarray(increments, float)))[::-1]
    a = a[np.isfinite(a)]
    k = max(20, int(len(a) * frac))
    if k >= len(a):
        return None
    xk = a[k]
    top = a[:k]; top = top[top > 0]
    if len(top) < 5 or xk <= 0:
        return None
    return float(1.0 / np.mean(np.log(top / xk)))
