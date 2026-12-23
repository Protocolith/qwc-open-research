# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""L-SHIFT (the distribution-drift law) — a universal regime-change / anomaly early-warning.

Every other law reads a *static* measured F. L-SHIFT measures how fast F itself *moves*:
the Wasserstein-1 distance between the increment distribution in two adjacent windows. A
spike = the generating distribution shifted = a regime change / anomaly. Domain-agnostic:
market regime shifts, satellite faults, grid stress, health deterioration — the same signal.
"""
from __future__ import annotations

import numpy as np

_Q = np.linspace(0.0, 1.0, 200)


def wasserstein1(a: np.ndarray, b: np.ndarray) -> float:
    """1-D Wasserstein-1 (earth-mover) distance via matched quantiles — cheap and robust."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float(np.mean(np.abs(np.quantile(a, _Q) - np.quantile(b, _Q))))


def distribution_drift(series: np.ndarray, *, window: int = 500, step: int = 100,
                       on_increments: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Rolling drift of the measured distribution.

    Returns (index, drift) where drift[k] is the Wasserstein-1 distance between the
    distribution in [i-window, i] and the preceding [i-2·window, i-window]. High values flag
    a distribution shift. Operate on increments (default) so a pure level trend is ignored.
    """
    x = np.asarray(series, float)
    x = x[np.isfinite(x)]
    r = np.diff(x) if on_increments else x
    idx, drift = [], []
    i = 2 * window
    while i <= len(r):
        d = wasserstein1(r[i - window:i], r[i - 2 * window:i - window])
        idx.append(i); drift.append(d)
        i += step
    return np.array(idx), np.array(drift)


def drift_zscore(drift: np.ndarray) -> np.ndarray:
    """Standardize a drift series so alerts are threshold-able (e.g. z>3 = anomaly)."""
    drift = np.asarray(drift, float)
    mu, sd = np.nanmean(drift), np.nanstd(drift)
    return (drift - mu) / sd if sd > 0 else np.zeros_like(drift)
