# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""L-CONFORMAL: a corridor coverage guarantee without distributional assumptions.

This is a **correctness** property, not an advantage: split conformal is a standard method
(Vovk, Lei and others), and in efficiency the QWC corridor only equalled EWMA
(`L-EFFICIENCY.json`, after the horizon correction: PARITY, +0.0 %).

The history of this law shows how the honesty protocol works:

* **Naive version: failed.** Split conformal on overlapping windows kept its guarantee in only
  **4 of 12** cases. Increments over overlapping windows are autocorrelated, and the guarantee
  needs exchangeability.
* **Corrected version: 9 of 9.** On NON-overlapping increments with step T the coverage was
  0.746-0.813 for a target of 0.75.

The module does two things that the research script did not.

1. **An honest test of "the guarantee held".** The earlier criterion compared sample coverage
   with 0.75 by eye, and counted 0.746 as a pass. The right question is whether coverage is
   significantly BELOW the target given sampling noise. Coverage for a fixed calibration is
   distributed as Beta(k, n+1-k), so the variance adds calibration noise and test noise:
   a(1-a) * (1/n_cal + 1/n_test).
2. **Adaptive conformal inference (ACI, Gibbs and Candes 2021) without clipping.** Financial
   series are not exchangeable even on non-overlapping increments, because volatility
   clustering remains. ACI guarantees the long-run miss rate under ANY dependence:
   |mean miss - a| <= (max(a1, 1-a1) + g) / (g*T).
   An earlier implementation "converged to 0.54-0.80" because a_t was clipped to (0, 1); the
   theorem requires allowing a_t <= 0 (infinite corridor) and a_t >= 1 (empty corridor).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

STATUS = "proven-correctness"
EFFICIENCY_STATUS = "PARITY with EWMA (L-EFFICIENCY, corrected at matched horizon)"
DEFAULT_HORIZONS = (1, 4, 8)
DEFAULT_ALPHA = 0.25


def _norm_sf(z: float) -> float:
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def nonoverlapping_scores(level: NDArray[np.float64], horizon: int) -> NDArray[np.float64]:
    """|X(t+T) - X(t)| with step T: windows do not overlap."""
    x = np.asarray(level, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) <= horizon:
        return np.empty(0)
    return np.abs(x[horizon:] - x[:-horizon])[::horizon]


def conformal_quantile(scores: NDArray[np.float64], alpha: float) -> float:
    """k-th order statistic, k = ceil((n+1)(1-a)); infinity if k > n."""
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    k = math.ceil((n + 1) * (1.0 - alpha))
    if n == 0 or k > n:
        return float("inf")
    return float(s[max(k, 1) - 1])


@dataclass(frozen=True)
class SplitConformal:
    horizon: int
    n_calibration: int
    n_test: int
    target: float
    half_width: float
    coverage: float
    #: p for H0 "true coverage is not below the target" against "below". A small p is a failure.
    p_below_target: float
    guarantee_consistent: bool | None


def split_conformal(level: NDArray[np.float64], *, horizon: int,
                    alpha: float = DEFAULT_ALPHA, calib_frac: float = 0.5) -> SplitConformal:
    u = nonoverlapping_scores(level, horizon)
    c = int(len(u) * calib_frac)
    cal, test = u[:c], u[c:]
    nan = float("nan")
    if len(cal) < 50 or len(test) < 50:
        return SplitConformal(horizon, len(cal), len(test), 1 - alpha, nan, nan, nan, None)
    q = conformal_quantile(cal, alpha)
    cov = float(np.mean(test <= q))
    se = math.sqrt(alpha * (1 - alpha) * (1 / len(cal) + 1 / len(test)))
    p = 1.0 - _norm_sf((cov - (1 - alpha)) / se)          # small when coverage is BELOW the target
    return SplitConformal(horizon, len(cal), len(test), 1 - alpha, q, cov, p, bool(p >= 0.05))


@dataclass(frozen=True)
class AdaptiveConformal:
    horizon: int
    n: int
    target: float
    gamma: float
    coverage: float
    #: Theoretical bound on |mean miss - a| from the Gibbs-Candes theorem.
    bound: float
    bound_satisfied: bool | None
    #: Share of steps with an infinite corridor (a_t <= 0): the honest price of the guarantee.
    infinite_fraction: float


def adaptive_conformal(level: NDArray[np.float64], *, horizon: int,
                       alpha: float = DEFAULT_ALPHA, gamma: float = 0.005,
                       warmup: int = 50, window: int | None = 500) -> AdaptiveConformal:
    """ACI: a_{t+1} = a_t + g(a - err_t); the corridor is a quantile of past scores."""
    u = nonoverlapping_scores(level, horizon)
    nan = float("nan")
    steps = len(u) - warmup
    if steps < 100:
        return AdaptiveConformal(horizon, max(steps, 0), 1 - alpha, gamma, nan, nan, None, nan)
    a_t = alpha
    errs = np.empty(steps)
    infinite = 0
    for j, t in enumerate(range(warmup, len(u))):
        past = u[max(0, t - window):t] if window else u[:t]
        if a_t <= 0.0:
            q = float("inf")
            infinite += 1
        elif a_t >= 1.0:
            q = -float("inf")
        else:
            q = conformal_quantile(past, a_t)
        err = 0.0 if u[t] <= q else 1.0
        errs[j] = err
        a_t = a_t + gamma * (alpha - err)
    miss = float(errs.mean())
    bound = (max(alpha, 1 - alpha) + gamma) / (gamma * steps)
    return AdaptiveConformal(horizon, steps, 1 - alpha, gamma, 1.0 - miss, bound,
                             bool(abs(miss - alpha) <= bound + 1e-12), infinite / steps)


@dataclass(frozen=True)
class ConformalDiagnosis:
    split: tuple[SplitConformal, ...]
    adaptive: tuple[AdaptiveConformal, ...]
    #: The split guarantee was not rejected at any horizon.
    split_consistent: bool | None
    status: str = STATUS
    efficiency_status: str = EFFICIENCY_STATUS


def diagnose(level: NDArray[np.float64], *, horizons: tuple[int, ...] = DEFAULT_HORIZONS,
             alpha: float = DEFAULT_ALPHA) -> ConformalDiagnosis:
    split = tuple(split_conformal(level, horizon=h, alpha=alpha) for h in horizons)
    adaptive = tuple(adaptive_conformal(level, horizon=h, alpha=alpha) for h in horizons)
    flags = [s.guarantee_consistent for s in split if s.guarantee_consistent is not None]
    return ConformalDiagnosis(split, adaptive, all(flags) if flags else None)
