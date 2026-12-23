# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""STATE/L2: diffusion structure of the segment state (Lamperti to Ornstein-Uhlenbeck).

What the law states. L2 follows the standardised displacement of a segment
Y(A) = D(A) / (scale * sqrt(A)), where D(A) is the displacement of the open price from the
anchor P0 at age A. Under driftless diffusion the change of variable tau = log A (the Lamperti
transform, a classical exact result) turns Y into a stationary Ornstein-Uhlenbeck process with
theta = 1/2, hence corr(Y(A1), Y(A2)) = sqrt(A1/A2).

**Correction of 2026-09-13 to the study of 2026-07-14: three measurement defects.**

1. *The prediction was stated for the wrong quantity.* The earlier script fixed the direction by
   the sign at A1, so it measured |W(A1)| and W(A2)*sign W(A1). For such a folded pair the
   correlation of a Gaussian walk is not sqrt(A1/A2) but ``folded_correlation`` below
   (Cov = A1(1 - 2/pi), Var|W1| = A1(1 - 2/pi), Var(W2 sign W1) = A2 - 2A1/pi). This alone
   closes about 63 % of the "40-70 % gap" previously attributed to barrier censoring; the
   barrier simulation used the UNfolded quantity, so its "57 % closed" is not confirmed as a
   quantitative result.
2. *Different ATR values at the two ages lower the correlation* even for pure Brownian motion
   (0.361 against 0.392). The scale must be known at the anchor and shared by both ages.
3. *The folded Pearson correlation depends on the tails.* On independent t(3) increments it is
   0.06-0.10 above the Gaussian formula, and a shuffled series used as the null does not
   separate a legitimate GARCH martingale from momentum. No verdict can rest on that statistic.

**The robust form measured by this module.** sqrt(A1/A2) is equivalent to two conditions:
Cov(W1, W2) = Var W1 and Var W proportional to A. The first gives the ratio

    R(A1, A2) = sum W1*W2 / sum W1^2 = 1

for ANY martingale with finite variance (Gaussian, heavy-tailed, GARCH) without folding by
sign. Momentum gives R > 1, reversion R < 1. Normalising by the scale at the anchor does not
bias the ratio, because that scale is known before the segment starts.

Hence the honest status: **STATE/L2 is not an independent law but a consequence of A1
(martingale, L-MART) and of linear variance (L-THERM, zeta(2) about 1).**

**The law does not work as a gatekeeper** (`H7-refusal-gatekeeper.json`, REFUTED).

The module uses the public anchor only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._numeric import pearson
from .readout import WaveReadout

STATUS = "corollary of A1 + linear variance (corrected 2026-09-13); gatekeeper REFUTED (H7)"
DEFAULT_PAIRS = ((1, 3), (1, 5), (1, 9), (2, 5), (3, 9), (5, 9))
SCALE_WINDOW = 14


def naive_correlation(a1: int, a2: int) -> float:
    """Unfolded OU correlation from the Lamperti transform: sqrt(A1/A2)."""
    return math.sqrt(a1 / a2)


def folded_correlation(a1: int, a2: int) -> float:
    """Correlation of the same pair when the direction is fixed by the sign at A1."""
    return math.sqrt(a1 * (1.0 - 2.0 / math.pi) / (a2 - 2.0 * a1 / math.pi))


def leg_displacements(open_: NDArray[np.float64], readout: WaveReadout,
                      ages: tuple[int, ...], *, scale_window: int = SCALE_WINDOW
                      ) -> NDArray[np.float64]:
    """Matrix D(A)/scale by segment (rows) and age (columns).

    The scale is the mean |delta open| over ``scale_window`` bars before the anchor: it is known
    before the segment starts and shared by all ages. Only segments that survive to the oldest age
    are used.
    """
    op = np.asarray(open_, dtype=float)
    n = len(op)
    age = np.asarray(readout.age)
    top = max(ages)
    s = np.flatnonzero(age == 0)
    s = s[(s >= scale_window) & (s + top < n)]
    s = s[age[s + top] == top]
    abs_d = np.concatenate(([0.0], np.cumsum(np.abs(np.diff(op)))))
    scale = (abs_d[s] - abs_d[s - scale_window]) / scale_window
    ok = np.isfinite(scale) & (scale > 0)
    s, scale = s[ok], scale[ok]
    return np.column_stack([(op[s + a] - op[s]) / scale for a in ages])


@dataclass(frozen=True)
class PairCheck:
    a1: int
    a2: int
    n: int
    #: R = sum W1*W2 / sum W1^2; a martingale gives exactly 1.
    ratio: float
    ci_low: float
    ci_high: float
    #: Sample correlation and its prediction sqrt(A1/A2), for reference.
    correlation: float
    predicted_correlation: float
    consistent: bool | None


@dataclass(frozen=True)
class StateDiagnosis:
    pairs: tuple[PairCheck, ...]
    #: Var W(A) / (A * Var W(1)) by age; linear variance gives 1.
    variance_per_age: dict[int, float]
    #: The Lamperti-OU structure is consistent for every pair (Bonferroni-corrected
    #: intervals contain 1).
    lamperti_consistent: bool | None
    #: > 1: momentum inside the segment; < 1: reversion; None: not rejected.
    deviation: str | None
    status: str = STATUS


def diagnose(open_: NDArray[np.float64], readout: WaveReadout, *,
             pairs: tuple[tuple[int, int], ...] = DEFAULT_PAIRS, n_boot: int = 400,
             seed: int = 0, min_legs: int = 200) -> StateDiagnosis:
    ages = tuple(sorted({a for p in pairs for a in p} | {1}))
    col = {a: j for j, a in enumerate(ages)}
    w = leg_displacements(open_, readout, ages)
    m = len(w)
    nan = float("nan")
    if m < min_legs:
        empty = tuple(PairCheck(a1, a2, m, nan, nan, nan, nan, naive_correlation(a1, a2), None)
                      for a1, a2 in pairs)
        return StateDiagnosis(empty, {}, None, None)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    tail = 100.0 * 0.025 / len(pairs)                    # Bonferroni over pairs
    checks = []
    for a1, a2 in pairs:
        w1, w2 = w[:, col[a1]], w[:, col[a2]]
        ratio = float(np.sum(w1 * w2) / np.sum(w1 * w1))
        boot = (w1[idx] * w2[idx]).sum(axis=1) / (w1[idx] ** 2).sum(axis=1)
        lo, hi = (float(v) for v in np.percentile(boot, [tail, 100.0 - tail]))
        checks.append(PairCheck(a1, a2, m, ratio, lo, hi,
                                pearson(w1, w2), naive_correlation(a1, a2),
                                bool(lo <= 1.0 <= hi)))
    base = float(np.mean(w[:, col[1]] ** 2))
    variance = {a: float(np.mean(w[:, col[a]] ** 2) / (a * base)) for a in ages}
    consistent = all(c.consistent for c in checks)
    deviation = None
    if not consistent:
        above = sum(c.ci_low > 1.0 for c in checks)
        below = sum(c.ci_high < 1.0 for c in checks)
        deviation = "momentum" if above > below else "mean-reversion" if below > above else "mixed"
    return StateDiagnosis(tuple(checks), variance, consistent, deviation)
