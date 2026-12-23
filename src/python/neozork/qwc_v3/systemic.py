# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Dependence measures for a pair of series from `/v3/qwc/systemic`: local volatility, clocks, co-jumps.

Kept outside `server/routes/qwc_v3.py` so that one implementation serves both the law route
(panel, medians over pairs) and single-pair callers.
"""
from __future__ import annotations

import numpy as np


def loo_sigma(r: np.ndarray, w: int = 25) -> np.ndarray:
    """Leave-one-out local volatility: root mean variance over +/- w bars without the current bar."""
    a2 = r ** 2; n = len(r); cs = np.concatenate([[0.0], np.cumsum(a2)]); s = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - w), min(n, i + w + 1)
        s[i] = np.sqrt(max((cs[hi] - cs[lo] - a2[i]) / max(hi - lo - 1, 1), 1e-20))
    return s


def log_variance(sigma: np.ndarray) -> np.ndarray:
    """Log of local variance: the correlation of two such series is business-clock synchrony (G07)."""
    return np.log(sigma ** 2)


def cojump_ratio(ri: np.ndarray, rj: np.ndarray, sig_i: np.ndarray, sig_j: np.ndarray,
                 k: float) -> float | None:
    """Share of co-jumps (|r| > k*sigma in both) relative to independence; None if no jumps (G08)."""
    ji = np.abs(ri) > k * sig_i; jj = np.abs(rj) > k * sig_j
    pi, pj = ji.mean(), jj.mean()
    if pi > 0 and pj > 0:
        return float((ji & jj).mean() / (pi * pj))
    return None
