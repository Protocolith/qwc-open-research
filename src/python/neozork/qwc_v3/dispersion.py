# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""L-DISP: clustering of dispersion. The statement holds; there is no forecasting advantage.

The law consists of two claims with different status, and they must not be mixed.

1. **Statement: ``proven``** (`L-DISP.json`, n = 78462). Squared increments are
   autocorrelated: the median Ljung-Box statistic on r^2 at 20 lags is **10 257** (p = 0)
   against **26.2** (p = 0.158) for Brownian motion.

2. **Forecast: ``PARITY``, no advantage** (`W1.1-LDISP-vs-HARRV.json`, 37 series, out of
   sample). A forecast from the measured shape of increments has a median QLIKE of **0.566**
   against **0.569** for HAR-RV (-0.4 %, p = 0.687, wins on only 43 % of series). A plain EWMA
   (RiskMetrics, lambda = 0.94) beats both: **0.517**. Stating a property is not the same as
   having a forecasting advantage.

The module reproduces both claims on a submitted series: the clustering statistic, and a fair
contest against the models used in practice to forecast variance. The field
``forecast_edge_status`` carries the panel verdict; ``best_model`` says what won on THIS series.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ._numeric import dot, lstsq_householder

from .martingale import ljung_box

FORECAST_EDGE_STATUS = "PARITY (W1.1: QLIKE 0.566 vs HAR-RV 0.569, EWMA 0.517 best)"
MODELS = ("L-DISP", "HAR-RV", "EWMA", "AR(1)", "mean-22")

_START = 25


def clustering(returns: NDArray[np.float64], lags: int = 20) -> tuple[float, float]:
    """Ljung-Box on squared increments: does dispersion have memory?"""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    return ljung_box(r**2, lags=lags)


def realized_variance_blocks(returns: NDArray[np.float64], agg: int = 5
                             ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Realised variance over blocks of ``agg`` increments (series scaled to sigma = 1)."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    sd = r.std()
    if sd == 0 or len(r) < agg:
        return np.empty(0), np.empty((0, agg))
    r = r / sd
    m = len(r) // agg
    blocks = r[: m * agg].reshape(m, agg)
    rv = np.maximum((blocks**2).sum(axis=1), 1e-8)
    return rv, blocks


def qlike(true: NDArray[np.float64], pred: NDArray[np.float64]) -> float:
    """QLIKE, a variance-forecast loss that is robust to noise in RV. Lower is better."""
    p = np.maximum(np.asarray(pred, dtype=float), 1e-10)
    t = np.maximum(np.asarray(true, dtype=float), 1e-10)
    return float(np.mean(t / p - np.log(t / p) - 1.0))


def _har_row(lrv: NDArray[np.float64], i: int) -> list[float]:
    return [1.0, lrv[i - 1], float(lrv[i - 5:i].mean()), float(lrv[i - 22:i].mean())]


def _ldisp_row(lrv: NDArray[np.float64], blocks: NDArray[np.float64], i: int) -> list[float]:
    """HAR terms plus the shape of increments over the past 22 blocks: what the law asserts."""
    win = blocks[i - 22:i].ravel()
    s = win.std() + 1e-12
    z = (win - win.mean()) / s
    kurt = float(np.mean(z**4) - 3.0)
    q95 = float(np.quantile(np.abs(z), 0.95) / (np.mean(np.abs(z)) + 1e-12))
    return [*_har_row(lrv, i), float(np.log1p(max(kurt, -0.9))), q95]


def _ols(x: list[list[float]], y: NDArray[np.float64]) -> NDArray[np.float64]:
    # not np.linalg.lstsq: LAPACK is not bitwise reproducible, see _numeric.lstsq_householder
    return np.asarray(lstsq_householder(x, np.asarray(y, dtype=float).tolist()), dtype=float)


@dataclass(frozen=True)
class ForecastBenchmark:
    n_train: int
    n_test: int
    qlike: dict[str, float] = field(default_factory=dict)
    best_model: str | None = None
    #: Our forecast is strictly better than all four practical models on this series.
    ldisp_beats_all: bool | None = None


def forecast_benchmark(returns: NDArray[np.float64], *, agg: int = 5,
                       holdout: float = 0.30, ewma_lambda: float = 0.94) -> ForecastBenchmark:
    """One-block-ahead out-of-sample RV forecast; coefficients come from the training part only."""
    rv, blocks = realized_variance_blocks(returns, agg)
    n = len(rv)
    split = int(n * (1 - holdout))
    if split - _START < 200 or n - split < 80:
        return ForecastBenchmark(max(0, split - _START), max(0, n - split))

    lrv = np.log(rv)
    train = range(_START, split)
    test = range(split, n)
    y_train = lrv[_START:split]
    truth = rv[split:]
    preds: dict[str, NDArray[np.float64]] = {}

    b = _ols([_har_row(lrv, i) for i in train], y_train)
    preds["HAR-RV"] = np.exp([dot(b, _har_row(lrv, i)) for i in test])

    b = _ols([_ldisp_row(lrv, blocks, i) for i in train], y_train)
    preds["L-DISP"] = np.exp([dot(b, _ldisp_row(lrv, blocks, i)) for i in test])

    b = _ols([[1.0, lrv[i - 1]] for i in train], y_train)
    preds["AR(1)"] = np.exp([float(b[0] + b[1] * lrv[i - 1]) for i in test])

    v = float(rv[:_START].mean())
    ewma = np.empty(n)
    for i in range(n):
        ewma[i] = v                      # forecast for block i, made before it is seen
        v = ewma_lambda * v + (1.0 - ewma_lambda) * rv[i]
    preds["EWMA"] = ewma[split:]

    preds["mean-22"] = np.array([rv[i - 22:i].mean() for i in test])

    scores = {m: qlike(truth, preds[m]) for m in MODELS}
    best = min(scores, key=scores.__getitem__)
    others = [scores[m] for m in MODELS if m != "L-DISP"]
    return ForecastBenchmark(split - _START, n - split, scores, best,
                             bool(scores["L-DISP"] < min(others)))


@dataclass(frozen=True)
class DispersionDiagnosis:
    clustering_q: float
    clustering_p: float
    #: Clustering of dispersion was detected (the statement part of the law is proven).
    clustered: bool | None
    forecast: ForecastBenchmark
    forecast_edge_status: str = FORECAST_EDGE_STATUS


def diagnose(returns: NDArray[np.float64], *, lags: int = 20, alpha: float = 0.01
             ) -> DispersionDiagnosis:
    q, p = clustering(returns, lags)
    clustered = bool(p < alpha) if np.isfinite(p) else None
    return DispersionDiagnosis(q, p, clustered, forecast_benchmark(returns))
