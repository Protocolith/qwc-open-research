# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""L-THERM and L-FDT: the thermodynamic frame and the response to a shock.

**L-THERM** (`L-THERM.json`, n = 96000). Scaling of the partition function
M(q,h) = E|R_h|^q ~ h^zeta(q). For Brownian motion zeta(q) = q/2 is **exactly linear**
(monofractal, ordinary diffusion).

Measured: zeta(1) = 0.51, **zeta(2) = 0.97**, zeta(4) = 1.58. The honest reading has two parts,
and both matter:

* **zeta(2) about 1: variance is LINEAR in time.** The Einstein relation and the
  fluctuation-dissipation theorem are **intact at second order**. There is no "anomalous
  thermodynamics" at the level of variance.
* **zeta(q) is CONCAVE:** zeta(4) = 1.58 < 2*zeta(2) = 1.94. The scaling of **higher moments**
  is anomalous: intermittency, volatility clustering.

**L-FDT** (`L-FDT.json`, n = 19999). The linear response after a shock follows the
autocorrelation of |r|: correlation **0.99** against **0.65** for Brownian motion. This is a
fluctuation-dissipation relation for volatility: the system responds to a shock the way it
fluctuates on its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from ._numeric import ols_slope, pearson

DEFAULT_HORIZONS = (1, 2, 4, 8, 16, 32, 64)
DEFAULT_ORDERS = (1.0, 2.0, 4.0)


def zeta_of_q(returns: NDArray[np.float64], q: float, *,
              horizons: tuple[int, ...] = DEFAULT_HORIZONS) -> float:
    """Scaling exponent zeta(q): regression of log M(q,h) on log h.

    M(q,h) = E|R_h|^q, where R_h is the sum of `h` consecutive increments. For Brownian motion
    zeta(q) = q/2 for every q.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    log_m, log_h = [], []
    for h in horizons:
        n = (len(r) // h) * h
        if n < h * 200:
            continue
        agg = r[:n].reshape(-1, h).sum(axis=1)
        moment = float(np.mean(np.abs(agg) ** q))
        if moment <= 0:
            continue
        log_m.append(np.log(moment))
        log_h.append(np.log(h))
    if len(log_h) < 4:
        return float("nan")
    return ols_slope(log_h, log_m)


@dataclass(frozen=True)
class ThermoDiagnosis:
    """L-THERM: is the scaling linear or anomalous, and at which order?"""

    zeta: dict[float, float]
    #: zeta(2) about 1: variance is linear in time, Einstein/FDT intact.
    einstein_second_order: bool
    #: zeta(4) < 2*zeta(2): higher moments are anomalous (intermittency).
    concave: bool
    #: Largest deviation of zeta(q) from q/2: the distance from a monofractal.
    deviation_from_monofractal: float


def diagnose_thermo(returns: NDArray[np.float64], *,
                    orders: tuple[float, ...] = DEFAULT_ORDERS,
                    horizons: tuple[int, ...] = DEFAULT_HORIZONS,
                    einstein_tol: float = 0.10,
                    concave_tol: float = 0.05) -> ThermoDiagnosis:
    """Full L-THERM: zeta(q) over a set of orders plus two verdicts.

    `concave_tol` is mandatory. Without a tolerance the verdict "concave" would fire on PURE
    Brownian motion: zeta(4) = 2.012 was measured there against 2*zeta(2) = 2.018, a gap of 0.006
    that is only sampling noise. The real concavity is much larger: 1.58 against 1.94, a gap of
    0.36.
    """
    zeta = {q: zeta_of_q(returns, q, horizons=horizons) for q in orders}

    z2 = zeta.get(2.0, float("nan"))
    z4 = zeta.get(4.0, float("nan"))

    einstein = bool(np.isfinite(z2) and abs(z2 - 1.0) <= einstein_tol)
    concave = bool(np.isfinite(z2) and np.isfinite(z4)
                   and (2.0 * z2 - z4) > concave_tol)

    finite = [(q, v) for q, v in zeta.items() if np.isfinite(v)]
    deviation = max((abs(v - q / 2.0) for q, v in finite), default=float("nan"))

    return ThermoDiagnosis(
        zeta=zeta,
        einstein_second_order=einstein,
        concave=concave,
        deviation_from_monofractal=deviation,
    )


def _acf(x: NDArray[np.float64], lags: int) -> NDArray[np.float64]:
    dev = x - x.mean()
    denom = float((dev**2).sum())
    if denom == 0:
        return np.full(lags, np.nan)
    return np.array([float((dev[k:] * dev[:-k]).sum()) / denom
                     for k in range(1, lags + 1)])


def response_after_shock(returns: NDArray[np.float64], *, lags: int = 30,
                         quantile: float = 0.95) -> NDArray[np.float64]:
    """Mean normalised response of |r| after a large shock.

    A shock is a bar whose |r| is above a quantile. The response at lag k is the mean |r| k bars
    after such events, divided by the unconditional mean. A value of 1 means "no trace left".
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    a = np.abs(r)
    if len(a) < lags + 100:
        return np.full(lags, np.nan)
    base = float(a.mean())
    if base == 0:
        return np.full(lags, np.nan)

    threshold = float(np.quantile(a, quantile))
    idx = np.flatnonzero(a > threshold)
    idx = idx[idx < len(a) - lags]
    if len(idx) < 30:
        return np.full(lags, np.nan)

    out = np.empty(lags)
    for k in range(1, lags + 1):
        out[k - 1] = float(a[idx + k].mean()) / base
    return out


@dataclass(frozen=True)
class FdtDiagnosis:
    """L-FDT: does the response to a shock match the system's own fluctuations?"""

    response: list[float]
    acf_abs: list[float]
    #: Correlation of the response curve with the autocorrelation of |r|: 0.99 here, 0.65 for BM.
    response_acf_correlation: float
    fdt_holds: bool


def diagnose_fdt(returns: NDArray[np.float64], *, lags: int = 30,
                 quantile: float = 0.95, threshold: float = 0.9) -> FdtDiagnosis:
    """L-FDT: response after a shock against the autocorrelation of |r|.

    A fluctuation-dissipation relation states that the response of a system to an external shock is
    determined by its own equilibrium fluctuations. Here this is tested literally: the decay curve
    of the response is compared with the autocorrelation of |r|.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]

    resp = response_after_shock(r, lags=lags, quantile=quantile)
    acf = _acf(np.abs(r), lags)

    ok = np.isfinite(resp) & np.isfinite(acf)
    if ok.sum() < 5:
        corr = float("nan")
    else:
        a, b = resp[ok], acf[ok]
        if a.std() == 0 or b.std() == 0:
            corr = float("nan")
        else:
            corr = pearson(a, b)

    return FdtDiagnosis(
        response=[float(v) for v in resp],
        acf_abs=[float(v) for v in acf],
        response_acf_correlation=corr,
        fdt_holds=bool(np.isfinite(corr) and corr >= threshold),
    )
