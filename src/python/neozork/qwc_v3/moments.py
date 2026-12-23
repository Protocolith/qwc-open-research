# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""L-TAIL and L-SKEW: tail asymmetry and skewness.

Both laws are **conditional**, and the module must preserve this rather than smooth it over.

**L-TAIL** (`proven-conditional`, n = 78462): tail asymmetry was found where it exists, in
**7 of 32** assets (about 22 %). Most crypto assets have symmetric tails. Brownian control:
symmetric. This is a law of the type "measured everywhere, fires in some places", and the
function returns a verdict per series, not a general statement.

**L-SKEW** (`proven-per-asset`, n = 78462): **31 of 32** assets have significant skewness
(D'Agostino test plus FDR correction), but **the sign differs between assets**; there is no
universal sign. Median skewness -0.08, Brownian control 0.72 (not significant). The function
therefore never states a direction of skewness "in general", only for a given series.

Practical consequence. "Our series are skewed to the left" would be a false generalisation. The
correct statement is "skewness is measurable and significant per asset, and has to be estimated
for each instrument separately".

References: Hill 1975; D'Agostino 1970; Benjamini and Hochberg 1995.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from neozork.qwc_v3.martingale import _norm_sf


def hill_alpha(sample: NDArray[np.float64], k: int) -> float:
    """Hill estimate of the tail index on the k largest order statistics.

    Expects POSITIVE values (one tail). For a two-sided analysis it is called separately on the
    right tail and on the absolute values of the left tail.
    """
    x = np.asarray(sample, dtype=float)
    x = x[np.isfinite(x) & (x > 0)]
    if len(x) < k + 1 or k < 2:
        return float("nan")
    top = np.sort(x)[-(k + 1):]
    threshold = top[0]
    if threshold <= 0:
        return float("nan")
    logs = np.log(top[1:] / threshold)
    mean_log = float(logs.mean())
    return 1.0 / mean_log if mean_log > 0 else float("nan")


def _tail_k(n: int, frac: float) -> int:
    """How many observations count as the tail. The choice of k is the main arbitrary step in EVT."""
    return max(2, int(n * frac))


@dataclass(frozen=True)
class TailAsymmetry:
    """L-TAIL for one series."""

    alpha_left: float
    alpha_right: float
    difference: float
    ci_low: float
    ci_high: float
    #: The CI of the difference excludes zero: asymmetry was detected in THIS series.
    asymmetric: bool
    n_tail: int


def tail_asymmetry(returns: NDArray[np.float64], *, frac: float = 0.05,
                   n_boot: int = 500, seed: int = 0,
                   ci: float = 0.95) -> TailAsymmetry:
    """L-TAIL: compares left and right tail indices by bootstrap.

    A smaller alpha means a heavier tail. `difference = alpha_left - alpha_right`: a positive
    difference means a heavier RIGHT tail.

    The verdict uses the confidence interval of the difference, not its sign: a sign always
    exists; whether the interval excludes zero is the question.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    k = _tail_k(n, frac)

    a_l = hill_alpha(-r[r < 0], k) if (r < 0).sum() > k else float("nan")
    a_r = hill_alpha(r[r > 0], k) if (r > 0).sum() > k else float("nan")
    diff = a_l - a_r

    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.choice(r, size=n, replace=True)
        kb = _tail_k(len(s), frac)
        left = -s[s < 0]
        right = s[s > 0]
        draws[b] = (
            hill_alpha(left, kb) - hill_alpha(right, kb)
            if len(left) > kb and len(right) > kb
            else np.nan
        )
    good = draws[np.isfinite(draws)]
    if len(good) < n_boot // 10:
        return TailAsymmetry(a_l, a_r, diff, float("nan"), float("nan"), False, k)

    tail_p = (1.0 - ci) / 2.0
    lo, hi = np.quantile(good, [tail_p, 1.0 - tail_p])
    return TailAsymmetry(a_l, a_r, diff, float(lo), float(hi),
                         bool(lo > 0 or hi < 0), k)


def dagostino_skew_test(x: NDArray[np.float64]) -> tuple[float, float, float]:
    """D'Agostino skewness test: (skewness, z, two-sided p).

    Implemented without scipy to keep it out of the runtime; agreement with
    `scipy.stats.skewtest` is fixed by a test.
    """
    a = np.asarray(x, dtype=float)
    a = a[np.isfinite(a)]
    n = len(a)
    if n < 8:
        return float("nan"), float("nan"), float("nan")

    dev = a - a.mean()
    m2 = float((dev**2).mean())
    m3 = float((dev**3).mean())
    if m2 <= 0:
        return float("nan"), float("nan"), float("nan")
    b1 = m3 / m2**1.5

    y = b1 * math.sqrt((n + 1) * (n + 3) / (6.0 * (n - 2)))
    beta2 = (3.0 * (n**2 + 27 * n - 70) * (n + 1) * (n + 3)
             / ((n - 2.0) * (n + 5) * (n + 7) * (n + 9)))
    w2 = -1.0 + math.sqrt(2.0 * (beta2 - 1.0))
    if w2 <= 1.0:
        return b1, float("nan"), float("nan")
    delta = 1.0 / math.sqrt(0.5 * math.log(w2))
    alpha = math.sqrt(2.0 / (w2 - 1.0))
    ratio = y / alpha
    z = delta * math.log(ratio + math.sqrt(ratio**2 + 1.0))
    return b1, z, 2.0 * _norm_sf(abs(z))


def moment_exists(tail_alpha: float | None, order: int) -> bool | None:
    """Does the moment of order `order` exist for a tail index `tail_alpha`?

    For a power-law tail with index alpha, moments of order **strictly below alpha** are finite.
    Hence no variance for alpha <= 2, no skewness for alpha <= 3, no kurtosis for alpha <= 4.

    Why the check is needed. Sample skewness can ALWAYS be computed and returns a number. On a
    Student distribution with df=3 (alpha about 2.4) it gives, for example, +2.44, a value that
    measures nothing and grows with the sample size. Returning it without a flag would mean
    publishing noise as a result.

    `None` means that the tail index is unknown and nothing can be decided.
    """
    if tail_alpha is None or not np.isfinite(tail_alpha):
        return None
    return bool(tail_alpha > order)


def benjamini_hochberg(pvalues: NDArray[np.float64],
                       q: float = 0.05) -> NDArray[np.bool_]:
    """Benjamini-Hochberg correction: which hypotheses are rejected at FDR <= q.

    This is the correction used in the L-SKEW evidence: "31/32 significant by D'Agostino + FDR".
    Without it, 32 independent tests at 0.05 would give 1.6 false positives on average.
    """
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    ranked = p[order]
    thresholds = q * np.arange(1, m + 1) / m
    passing = np.nonzero(ranked <= thresholds)[0]
    out = np.zeros(m, dtype=bool)
    if len(passing):
        out[order[: passing[-1] + 1]] = True
    return out


@dataclass(frozen=True)
class SkewPanel:
    """L-SKEW over a panel of assets, the way the law was tested."""

    skews: dict[str, float]
    pvalues: dict[str, float]
    significant: dict[str, bool]
    n_significant: int
    n_assets: int
    median_skew: float
    #: Do ALL significant assets share one sign? In our data they do not.
    universal_sign: bool


def skew_panel(series: dict[str, NDArray[np.float64]],
               *, q: float = 0.05) -> SkewPanel:
    """L-SKEW: D'Agostino test for each asset plus an FDR correction over the panel.

    Returns `universal_sign=False` when the signs of the significant skewness values disagree, and
    in our data they do. The field exists so that this is visible in the response instead of being
    lost in an average.
    """
    names = sorted(series)
    skews, pvals = {}, {}
    for name in names:
        b1, _, p = dagostino_skew_test(series[name])
        skews[name] = b1
        pvals[name] = p

    finite = np.array([pvals[n] if np.isfinite(pvals[n]) else 1.0 for n in names])
    flags = benjamini_hochberg(finite, q)
    significant = dict(zip(names, (bool(f) for f in flags), strict=True))

    sig_signs = {np.sign(skews[n]) for n in names
                 if significant[n] and np.isfinite(skews[n]) and skews[n] != 0}
    finite_skews = [skews[n] for n in names if np.isfinite(skews[n])]

    return SkewPanel(
        skews=skews,
        pvalues=pvals,
        significant=significant,
        n_significant=int(flags.sum()),
        n_assets=len(names),
        median_skew=float(np.median(finite_skews)) if finite_skews else float("nan"),
        universal_sign=len(sig_signs) <= 1,
    )
