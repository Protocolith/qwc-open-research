# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Normative laws (contract §4): every formula is a functional of the measured F.

Zero fitting anywhere: the empirical CDFs stored in the calibration snapshot ARE
the model. The Gaussian slice exists only as the contract's small-sample fallback.
"""

from __future__ import annotations

import math

import numpy as np

from .calibration import CalibrationSnapshot

N_MIN_DIST = 2000


def _empirical_cdf(sorted_samples: np.ndarray, x: float) -> float:
    """P(U <= x) from sorted samples."""
    return float(np.searchsorted(sorted_samples, x, side="right")) / len(sorted_samples)


def hold_probability(
    snapshot: CalibrationSnapshot, extension: float, horizon: int, regime: int
) -> float:
    """L-DPF: hold_probability(E, T, r) = 1 - F_T^(r)(-E). Falls back to the
    Gaussian slice when the conditioned sample is below N_MIN_DIST (contract §4)."""
    if extension < 0:
        raise ValueError("extension must be non-negative")
    samples = snapshot.samples(horizon, regime)
    if len(samples) < N_MIN_DIST:
        return hold_probability_gaussian(snapshot, extension, horizon, regime)
    return 1.0 - _empirical_cdf(samples, -extension)


def hold_probability_gaussian(
    snapshot: CalibrationSnapshot, extension: float, horizon: int, regime: int
) -> float:
    """Gaussian fallback: Phi(E / (sigma_r * sqrt(T)))."""
    sigma = snapshot.sigma_by_regime[regime]
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("gaussian fallback requires a positive measured sigma")
    z = extension / (sigma * math.sqrt(horizon))
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def confidence_decay_rate(
    snapshot: CalibrationSnapshot, extension: float, horizon: int, regime: int
) -> float:
    """L-THETA: finite difference of hold_probability across neighbouring T in t_set.

    Uses the next-larger horizon in the calibrated set; at the last horizon, the
    previous one (backward difference). Sign must be <= 0 for E > 0 (acceptance).
    """
    t_set = snapshot.t_set
    index = t_set.index(horizon)
    if index + 1 < len(t_set):
        t_next = t_set[index + 1]
        p_here = hold_probability(snapshot, extension, horizon, regime)
        p_next = hold_probability(snapshot, extension, t_next, regime)
        return (p_next - p_here) / (t_next - horizon)
    t_prev = t_set[index - 1]
    p_prev = hold_probability(snapshot, extension, t_prev, regime)
    p_here = hold_probability(snapshot, extension, horizon, regime)
    return (p_here - p_prev) / (horizon - t_prev)


def corridor_half_width(
    snapshot: CalibrationSnapshot, *, horizon: int = 3, regime: int, coverage: float = 0.75
) -> float:
    """L-ARC: solve corridor_coverage(-w, +w, T, r) = coverage against measured G_T^(r).

    With G the empirical CDF of the unprojected displacement, the symmetric width is
    found by bisection on w — no distributional assumption."""
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be in (0, 1)")
    return solve_half_width(snapshot.unprojected(horizon, regime), coverage)


def solve_half_width(unprojected: np.ndarray, coverage: float = 0.75) -> float:
    """Symmetric half-width w with G(w) - G(-w) = coverage for an arbitrary sample.

    Split out of ``corridor_half_width`` so the acceptance gate can solve the width on a
    training window and measure coverage on a disjoint one."""
    if not 0.0 < coverage < 1.0:
        raise ValueError("coverage must be in (0, 1)")
    samples = np.sort(np.asarray(unprojected, dtype=float))
    if len(samples) < 2:
        raise ValueError("corridor requires a non-trivial G sample")
    lo, hi = 0.0, float(np.max(np.abs(samples))) + 1e-9
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        got = _empirical_cdf(samples, mid) - _empirical_cdf(samples, -mid)
        if got < coverage:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def corridor_coverage(
    snapshot: CalibrationSnapshot, *, half_width: float, horizon: int, regime: int
) -> float:
    samples = snapshot.unprojected(horizon, regime)
    return _empirical_cdf(samples, half_width) - _empirical_cdf(samples, -half_width)


def make_composite(opens: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    """Closure theorem (contract §4): S(i) = 100 * sum_k w_k * ln(open_k(i)), sum w = 0.

    The returned series is used VERBATIM as the `open_` input of the anchor-free
    readout/calibration pipeline — all laws apply unchanged (proven N=2,3,4,6)."""
    keys = sorted(weights)
    if abs(sum(weights[k] for k in keys)) > 1e-10:
        raise ValueError("composite weights must sum to zero (market-neutral)")
    lengths = {len(opens[k]) for k in keys}
    if len(lengths) != 1:
        raise ValueError("composite legs must be aligned to a common calendar")
    series = np.zeros(lengths.pop())
    for k in keys:
        leg = opens[k].astype(float)
        if (leg <= 0).any():
            raise ValueError("composite legs must have positive prices")
        series += weights[k] * np.log(leg)
    return 100.0 * series


def confidence_rank_diag(hold_probabilities: dict[str, float]) -> dict[str, object]:
    """Cross-sectional confidence rank — DIAGNOSTIC ONLY.

    Contract §4 (final clause): this output is FORBIDDEN from being documented or
    used as a return predictor (return-IC ~= 0 is proven; doing so violates A1).
    The tag below is part of the contract, not decoration — keep it in every
    serialization of this output."""
    names = sorted(hold_probabilities)
    values = np.array([hold_probabilities[name] for name in names])
    # rank 0..n-1, ascending hold probability. Stable sort: equal probabilities keep
    # name order, so ties rank deterministically and the C++ port can match exactly
    # (numpy's default quicksort leaves tie order unspecified).
    order = values.argsort(kind="stable").argsort(kind="stable")
    return {
        "ranks": {name: int(order[i]) for i, name in enumerate(names)},
        "non_predictive": True,
        "contract_note": "hold-probability ranking diagnostic; NOT a return predictor (A1)",
    }
