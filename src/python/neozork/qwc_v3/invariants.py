# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""L-IOM (axiom A2) and L-SM (axiom A3): an HONEST BOUNDARY, not a predictor.

Status ``boundary-proven-both`` (`IOM-SM.json`, n = 78462). The law asserts the **absence** of
information: the state invariant and the scale invariant tell nothing about the sign or the
magnitude of the next increment (a "coin theorem"). Measured: direction AUC **0.499**,
magnitude AUC **0.496**, correlation with future |r| **0.009**; Brownian control 0.498.

An AUC equal to 0.5 therefore **supports** the law here. What is refuted is any claim that the
invariants predict something.

A second form of the same law is part of `acceptance.run_acceptance`: on anchor bars (E = 0)
the share of rises must lie in [0.45, 0.55]. That is a detector of readout errors, not a signal.

The proxy for the invariant is the coefficient of variation of |r| over a past window: it is
dimensionless and does not change when the series is multiplied by a constant. The window uses
only the past; the target is the next increment.

The boundary threshold is an **effect size**, not significance: at n of about 78 thousand the
standard error of the AUC is about 0.002, so any negligible deviation becomes significant. The
boundary counts as violated only if the AUC departs from 0.5 by more than ``tol`` (default 0.03,
as in the research script). p-values are returned alongside, so that both are visible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._numeric import pearson

STATUS = "boundary-proven-both"
DEFAULT_WINDOW = 32
DEFAULT_TOL = 0.03


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def mann_whitney_auc(score: NDArray[np.float64], event: NDArray[np.bool_]) -> float:
    """AUC as the Mann-Whitney statistic; ties receive the average rank."""
    s = np.asarray(score, dtype=float)
    y = np.asarray(event, dtype=bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    ranks = np.empty(len(s), dtype=float)
    # boundaries of groups of equal values
    edges = np.flatnonzero(np.diff(sorted_s)) + 1
    starts = np.concatenate(([0], edges))
    ends = np.concatenate((edges, [len(s)]))
    for a, b in zip(starts, ends):
        ranks[order[a:b]] = 0.5 * (a + 1 + b)
    return float((ranks[y].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def auc_pvalue(auc: float, n_pos: int, n_neg: int) -> float:
    """Two-sided p for H0: AUC = 0.5 (Mann-Whitney variance under the null)."""
    if not math.isfinite(auc) or n_pos == 0 or n_neg == 0:
        return float("nan")
    se = math.sqrt((n_pos + n_neg + 1) / (12.0 * n_pos * n_neg))
    return 2.0 * _norm_sf(abs(auc - 0.5) / se)


def invariant_proxy(returns: NDArray[np.float64], window: int = DEFAULT_WINDOW
                    ) -> NDArray[np.float64]:
    """Coefficient of variation of |r| over r[k:k+window]; a proxy for the target r[k+window]."""
    a = np.abs(np.asarray(returns, dtype=float))
    if len(a) <= window:
        return np.empty(0)
    view = np.lib.stride_tricks.sliding_window_view(a, window)[:-1]
    mean = view.mean(axis=1)
    std = view.std(axis=1)
    return std / (mean + 1e-12)


@dataclass(frozen=True)
class InvariantBoundary:
    n: int
    direction_auc: float
    direction_p: float
    magnitude_auc: float
    magnitude_p: float
    corr_future_abs_return: float
    #: The boundary holds: the invariant carries no information about sign or magnitude.
    boundary_holds: bool | None
    status: str = STATUS


def boundary(returns: NDArray[np.float64], *, window: int = DEFAULT_WINDOW,
             tol: float = DEFAULT_TOL) -> InvariantBoundary:
    """Checks both sides of the boundary on one series."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    proxy = invariant_proxy(r, window)
    target = r[window:]
    nan = float("nan")
    if len(proxy) < 200:
        return InvariantBoundary(len(proxy), nan, nan, nan, nan, nan, None)

    moved = target != 0.0
    up = target > 0
    d_auc = mann_whitney_auc(proxy[moved], up[moved])
    d_p = auc_pvalue(d_auc, int(up[moved].sum()), int((~up[moved]).sum()))

    absr = np.abs(target)
    big = absr > np.median(absr)
    m_auc = mann_whitney_auc(proxy, big)
    m_p = auc_pvalue(m_auc, int(big.sum()), int((~big).sum()))

    corr = pearson(proxy, absr) if absr.std() > 0 and proxy.std() > 0 else nan

    holds: bool | None
    if math.isfinite(d_auc) and math.isfinite(m_auc):
        holds = abs(d_auc - 0.5) < tol and abs(m_auc - 0.5) < tol
    else:
        holds = None
    return InvariantBoundary(len(proxy), d_auc, d_p, m_auc, m_p, corr, holds)
