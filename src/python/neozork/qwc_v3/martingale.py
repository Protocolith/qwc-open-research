# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""L-MART (axiom A1): martingale diagnostics of increments.

What is and what is NOT established.

The evidence record `L-MART.json` contains one number: a t-statistic of the mean of 1.16,
p = 0.24, n = 19999, Brownian control 1.11. Verdict: "the martingale holds, no drift".

WARNING: **this tests the UNCONDITIONAL mean, not the full martingale property.** A martingale
requires E[D_{t+1} | F_t] = 0 for any information F_t; a test of the mean checks only
E[D] = 0 overall. The condition is necessary but not sufficient: a series with a predictable
alternating sign has zero mean and is not a martingale.

The module therefore computes three things, not one:

1. **t-statistic of the mean**: reproduces the evidence record;
2. **variance ratio (Lo-MacKinlay)**, robust to heteroskedasticity: under a random walk
   VR(q) = 1, and a deviation reveals both trend and reversion;
3. **Ljung-Box**: is there any autocorrelation in the increments?

The first answers "is there drift", the second and third "is there predictability". Together
they are much closer to a real test of A1 than the mean alone.

References: Lo and MacKinlay 1988; Ljung and Box 1978.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


def _norm_sf(z: float) -> float:
    """One-sided tail of the standard normal, without scipy."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _chi2_sf(x: float, k: int) -> float:
    """Tail of the chi-squared distribution with k degrees of freedom (integer k, regularised Q).

    Implemented here to keep scipy out of the core: a finite sum for even k, erfc for odd k. The
    accuracy is more than sufficient: the order of the p-value matters, not its sixth digit.
    """
    if x <= 0 or k <= 0:
        return 1.0
    if k % 2 == 0:
        # Q(x; 2m) = exp(-x/2) * sum_{i=0}^{m-1} (x/2)^i / i!
        m = k // 2
        term, total = 1.0, 1.0
        for i in range(1, m):
            term *= (x / 2.0) / i
            total += term
        return math.exp(-x / 2.0) * total
    # Odd k: Q(x;1) = erfc(sqrt(x/2)), then recurse upwards by 2.
    q = math.erfc(math.sqrt(x / 2.0))
    if k == 1:
        return q
    term = math.sqrt(2.0 * x / math.pi) * math.exp(-x / 2.0)
    for j in range(3, k + 1, 2):
        q += term
        term *= x / (j - 0.0)
    return min(1.0, q)


def _newey_west_variance(x: NDArray[np.float64], lags: int) -> float:
    """Newey-West long-run variance of the mean (Bartlett kernel).

    The usual estimate sd^2/n is valid only for INdependent observations. Under autocorrelation it
    understates the standard error and the t-test over-rejects. Here autocovariances are summed
    with triangular weights, so the estimate is non-negative by construction.
    """
    n = len(x)
    dev = x - x.mean()
    gamma0 = float((dev**2).sum()) / n
    total = gamma0
    for k in range(1, min(lags, n - 1) + 1):
        gamma_k = float((dev[k:] * dev[:-k]).sum()) / n
        total += 2.0 * (1.0 - k / (lags + 1.0)) * gamma_k
    return max(total, 0.0)


def mean_tstat(increments: NDArray[np.float64], *,
               hac_lags: int | None = None) -> tuple[float, float]:
    """t-statistic for a zero mean and its two-sided p.

    This is the test that gave 1.16 / p = 0.24 in `L-MART.json`, but with a standard error robust
    to autocorrelation (Newey-West, Bartlett kernel). The naive sd/sqrt(n) is valid only for
    independent increments and gives false rejections on an autocorrelated series: on AR(1) with
    phi = 0.35 and zero drift it returned t = 2.41, p = 0.016, that is, "drift detected" where
    there is none.

    `hac_lags` defaults to the Newey-West rule floor(4*(n/100)^(2/9)).
    """
    x = np.asarray(increments, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return float("nan"), float("nan")
    if float(x.std(ddof=1)) == 0.0:
        return float("nan"), float("nan")

    lags = hac_lags if hac_lags is not None else int(4.0 * (n / 100.0) ** (2.0 / 9.0))
    lrv = _newey_west_variance(x, max(lags, 0))
    if lrv <= 0.0:
        return float("nan"), float("nan")

    t = float(x.mean()) / math.sqrt(lrv / n)
    return t, 2.0 * _norm_sf(abs(t))


def variance_ratio(level: NDArray[np.float64], q: int = 2) -> tuple[float, float, float]:
    """Lo-MacKinlay variance ratio test, robust to heteroskedasticity.

    Returns (VR, z, p). Under a random walk VR = 1.
    VR > 1 means positive autocorrelation (trend), VR < 1 means reversion to the mean.

    The heteroskedasticity-robust version matters in principle: financial series cluster
    volatility, and the ordinary version would reject a random walk because of clustering alone.
    """
    y = np.asarray(level, dtype=float)
    y = y[np.isfinite(y)]
    r = np.diff(y)
    n = len(r)
    if q < 2 or n < 2 * q:
        return float("nan"), float("nan"), float("nan")

    mu = r.mean()
    dev = r - mu
    var1 = float((dev**2).sum()) / (n - 1)
    if var1 == 0.0:
        return float("nan"), float("nan"), float("nan")

    # Variance of q-period increments, overlapping windows.
    rq = y[q:] - y[:-q]
    m = q * (n - q + 1) * (1.0 - q / n)
    varq = float(((rq - q * mu) ** 2).sum()) / m
    vr = varq / var1

    # Asymptotic variance under heteroskedasticity (Lo and MacKinlay 1988).
    denom = float((dev**2).sum()) ** 2
    theta = 0.0
    for j in range(1, q):
        num = float((dev[j:] ** 2 * dev[:-j] ** 2).sum())
        delta = num / denom * n
        theta += (2.0 * (q - j) / q) ** 2 * delta
    if theta <= 0:
        return vr, float("nan"), float("nan")

    z = (vr - 1.0) / math.sqrt(theta / n)
    return vr, z, 2.0 * _norm_sf(abs(z))


def ljung_box(increments: NDArray[np.float64], lags: int = 10) -> tuple[float, float]:
    """Ljung-Box statistic and its p: is there autocorrelation in the increments?"""
    x = np.asarray(increments, dtype=float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n <= lags + 1:
        return float("nan"), float("nan")
    dev = x - x.mean()
    denom = float((dev**2).sum())
    if denom == 0.0:
        return float("nan"), float("nan")
    q_stat = 0.0
    for k in range(1, lags + 1):
        rho = float((dev[k:] * dev[:-k]).sum()) / denom
        q_stat += rho**2 / (n - k)
    q_stat *= n * (n + 2)
    return q_stat, _chi2_sf(q_stat, lags)


@dataclass(frozen=True)
class MartingaleDiagnosis:
    """Three tests of A1 and a joint verdict."""

    n: int
    mean_t: float
    mean_p: float
    variance_ratio_q2: float
    variance_ratio_z: float
    variance_ratio_p: float
    ljung_box_q: float
    ljung_box_p: float
    #: No test rejected the martingale at the FAMILY level (see alpha_per_test).
    consistent_with_martingale: bool
    #: Which tests rejected; empty if none.
    rejected_by: tuple[str, ...]
    #: Threshold for a single test after the multiplicity correction.
    alpha_per_test: float


#: Number of tests in the joint verdict; needed for the multiplicity correction.
_N_TESTS = 3


def diagnose(level: NDArray[np.float64], *, alpha: float = 0.05,
             q: int = 2, lags: int = 10) -> MartingaleDiagnosis:
    """Full A1 diagnostics at the level of the series (not its increments).

    `level` is a level (log price or any additive series). Increments are taken inside, so that the
    wrong input cannot be passed by accident.

    `alpha` is the **family-wise** significance level, not the level of a single test.

    Why the correction is mandatory. There are three tests, and without a correction the verdict
    "martingale rejected" would fire on PURE Brownian motion in about 14 % of cases: 1 - 0.95^3.
    Measured on 200 runs, it was 16.5 %. Such a false rejection rate is unacceptable for axiom A1,
    on which the whole honesty protocol rests.

    Bonferroni correction: each test is judged at `alpha / 3`. It is conservative (the tests are not
    independent, so the true family level is below the stated one), and here conservatism is the
    right side to err on: it is better to miss a weak violation of A1 than to announce one that is
    not there.
    """
    y = np.asarray(level, dtype=float)
    r = np.diff(y[np.isfinite(y)])

    t, p_mean = mean_tstat(r)
    vr, z, p_vr = variance_ratio(y, q)
    lb, p_lb = ljung_box(r, lags)

    alpha_each = alpha / _N_TESTS
    rejected = []
    if np.isfinite(p_mean) and p_mean < alpha_each:
        rejected.append("mean")
    if np.isfinite(p_vr) and p_vr < alpha_each:
        rejected.append("variance_ratio")
    if np.isfinite(p_lb) and p_lb < alpha_each:
        rejected.append("ljung_box")

    return MartingaleDiagnosis(
        n=int(len(r)),
        mean_t=t, mean_p=p_mean,
        variance_ratio_q2=vr, variance_ratio_z=z, variance_ratio_p=p_vr,
        ljung_box_q=lb, ljung_box_p=p_lb,
        consistent_with_martingale=not rejected,
        rejected_by=tuple(rejected),
        alpha_per_test=alpha_each,
    )
