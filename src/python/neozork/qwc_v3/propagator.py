# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""L-SCHR: the character of the generator and the flow of the propagator.

What was tested (`L-SCHR.json`, n = 96000, verdict PASS):

> The transition density p(x,h) is **NOT the Gaussian heat kernel.**
>
> * **SCHR-1.** The characteristic exponent psi(k) = -log|phi(k)| is **sub-quadratic**: the
>   slope of log(-log|phi|) against log k is **1.49**, against **exactly 2.00** for Brownian
>   motion. The generator is therefore a non-local pseudo-differential operator (GH/NIG type),
>   not the local Laplacian.
> * **SCHR-2.** The propagator **flows** to a Gaussian under aggregation: the degrees of
>   freedom grow **2.3 -> 3.5** over horizons h = 1..256, while Brownian motion is scale
>   invariant (df = infinity at every horizon). The mechanism is therefore a **subordinated
>   convolution semigroup**.
>
> The heat kernel is rejected.

**What this means for "quantum" wording.** The naive Schroedinger form does **not** fit our
data, and this is our own numerical result, not an opinion. Any attempt to build on a
Schroedinger equation for price must first explain the slope 1.49.

The result also supports subordination (time change, Clark 1973): rejecting the heat kernel
points to the mechanism that does fit.

The core of the package depends only on numpy, so the degrees of freedom are estimated here
(grid MLE with a profiled scale) and not taken from scipy. Agreement with
`scipy.stats.t.fit` is fixed by a test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._numeric import ols_slope

#: Brownian motion gives exactly 2.0; below this threshold the generator is non-local.
BM_CHAR_SLOPE = 2.0
#: Threshold at which the verdict declares sub-quadratic behaviour (as in the study).
SUBQUADRATIC_BELOW = 1.7


def characteristic_exponent_slope(returns: NDArray[np.float64], *,
                                  xi_lo: float = 0.3, xi_hi: float = 3.0,
                                  n_xi: int = 40, phi_floor: float = 0.02) -> float:
    """SCHR-1: slope of log(-log|phi(k)|) against log k over a middle frequency band.

    For Brownian motion phi(k) = exp(-k^2/2), so -log|phi| = k^2/2 and the slope is **exactly 2**.
    A sub-quadratic slope means that the generator does not reduce to a second derivative: it is
    non-local.

    The band is limited on both sides on purpose: at small k the value -log|phi| drowns in
    estimation noise, at large k |phi| falls below the measurable level.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 100:
        return float("nan")
    z = (r - r.mean()) / (r.std() + 1e-12)

    xis = np.linspace(xi_lo, xi_hi, n_xi)
    phi = np.array([abs(complex(np.mean(np.exp(1j * xi * z)))) for xi in xis])
    keep = phi > phi_floor
    if keep.sum() < 6:
        return float("nan")

    x = np.log(xis[keep])
    y = np.log(-np.log(phi[keep]))
    return ols_slope(x, y)


def _t_loglik(z: NDArray[np.float64], df: float, scale: float) -> float:
    """Student log-likelihood with zero location."""
    if df <= 0 or scale <= 0:
        return -np.inf
    n = len(z)
    const = (math.lgamma((df + 1.0) / 2.0) - math.lgamma(df / 2.0)
             - 0.5 * math.log(df * math.pi) - math.log(scale))
    quad = np.log1p((z / scale) ** 2 / df).sum()
    return n * const - (df + 1.0) / 2.0 * float(quad)


def _profile_scale(z: NDArray[np.float64], df: float) -> float:
    """Scale that maximises the likelihood for fixed df.

    The first-order condition gives the fixed point s^2 = (df+1)/n * sum z^2/(df + z^2/s^2), which
    converges in about ten iterations.
    """
    s2 = max(float(np.mean(z**2)), 1e-12)
    for _ in range(60):
        w = (df + 1.0) / (df + (z**2) / s2)
        new = float(np.mean(w * z**2))
        if not np.isfinite(new) or new <= 0:
            break
        if abs(new - s2) < 1e-12 * max(s2, 1.0):
            s2 = new
            break
        s2 = new
    return math.sqrt(s2)


def student_df(sample: NDArray[np.float64], *,
               df_lo: float = 1.2, df_hi: float = 60.0) -> float:
    """Maximum-likelihood degrees of freedom of a Student distribution (location = 0).

    Estimated by a one-dimensional search over df with a profiled scale. The method of moments does
    not work here: it relies on kurtosis, which does not exist for df <= 4, and our data lie around
    2.3-3.5.
    """
    z = np.asarray(sample, dtype=float)
    z = z[np.isfinite(z)]
    if len(z) < 200 or z.std() == 0:
        return float("nan")

    def nll(df: float) -> float:
        return -_t_loglik(z, df, _profile_scale(z, df))

    # Coarse grid in log df, then golden section around the best point.
    grid = np.exp(np.linspace(math.log(df_lo), math.log(df_hi), 40))
    values = [nll(float(d)) for d in grid]
    best = int(np.argmin(values))
    lo = float(grid[max(best - 1, 0)])
    hi = float(grid[min(best + 1, len(grid) - 1)])

    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c, d = b - inv_phi * (b - a), a + inv_phi * (b - a)
    for _ in range(60):
        if nll(c) < nll(d):
            b = d
        else:
            a = c
        c, d = b - inv_phi * (b - a), a + inv_phi * (b - a)
        if abs(b - a) < 1e-4:
            break
    return (a + b) / 2.0


def df_at_horizon(returns: NDArray[np.float64], horizon: int) -> float:
    """Degrees of freedom of aggregated increments at horizon `horizon`."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = (len(r) // horizon) * horizon
    if n < horizon * 200:
        return float("nan")
    agg = r[:n].reshape(-1, horizon).sum(axis=1)
    agg = agg[np.isfinite(agg)]
    if len(agg) < 200 or agg.std() == 0:
        return float("nan")
    return student_df((agg - agg.mean()) / (agg.std() + 1e-12))


@dataclass(frozen=True)
class PropagatorDiagnosis:
    """L-SCHR: character of the generator and behaviour of the propagator under aggregation."""

    char_exponent_slope: float
    #: Slope < 2 means a non-local generator; the heat kernel does not fit.
    subquadratic: bool
    df_by_horizon: dict[int, float]
    #: df grows with the horizon: flow to a Gaussian, subordinated semigroup.
    flows_to_gaussian: bool
    heat_kernel_rejected: bool


def diagnose(returns: NDArray[np.float64], *,
             horizons: tuple[int, ...] = (1, 4, 16, 64, 256)) -> PropagatorDiagnosis:
    """Full L-SCHR diagnostics: SCHR-1 and SCHR-2 together.

    The verdict `heat_kernel_rejected` requires **both** signs. One is not enough: a sub-quadratic
    slope without the flow would mean an alpha-stable process, and a flow without sub-quadratic
    behaviour would simply be a Gaussian with a heavy start.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]

    slope = characteristic_exponent_slope(r)
    dfs = {h: df_at_horizon(r, h) for h in horizons}

    known = [(h, v) for h, v in sorted(dfs.items()) if np.isfinite(v)]
    flows = False
    if len(known) >= 2:
        # Flow to a Gaussian = degrees of freedom growing with the horizon.
        flows = known[-1][1] > known[0][1]

    subq = bool(np.isfinite(slope) and slope < SUBQUADRATIC_BELOW)
    return PropagatorDiagnosis(
        char_exponent_slope=slope,
        subquadratic=subq,
        df_by_horizon=dfs,
        flows_to_gaussian=flows,
        heat_kernel_rejected=bool(subq and flows),
    )
