# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Numerical primitives shared by the laws and their C++ port.

`ols_slope` replaces `np.polyfit(x, y, 1)[0]`. numpy solves least squares through LAPACK SVD
(dgelsd) with column scaling, so its result is not bitwise reproducible in any other language.
The closed-form slope differs from it by a few ULP (about 4e-16 on the diffusion exponent), but
the C++ port `numeric::polyfit_slope` repeats it EXACTLY: the mean uses np.mean (pairwise
summation), the sums of products use a sequential loop.
"""
from __future__ import annotations

import math

import numpy as np


def ols_slope(x, y) -> float:
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    mx = float(np.mean(xa))
    my = float(np.mean(ya))
    sxy = 0.0
    sxx = 0.0
    for xi, yi in zip(xa.tolist(), ya.tolist()):
        sxy += (xi - mx) * (yi - my)
        sxx += (xi - mx) * (xi - mx)
    return sxy / sxx if sxx > 0.0 else float("nan")


def pearson(a, b) -> float:
    """Replacement for `np.corrcoef(a, b)[0, 1]`.

    np.corrcoef computes the covariance through BLAS `dot`, whose SIMD kernels add in a
    hardware-dependent order, so it is not bitwise reproducible. Here the means use np.mean, the
    sums are sequential, and the result is clipped to [-1, 1] as in numpy. The difference from
    np.corrcoef is a few ULP.
    """
    xa = np.asarray(a, dtype=float)
    ya = np.asarray(b, dtype=float)
    mx = float(np.mean(xa))
    my = float(np.mean(ya))
    sxy = sxx = syy = 0.0
    for xi, yi in zip(xa.tolist(), ya.tolist()):
        dx = xi - mx
        dy = yi - my
        sxy += dx * dy
        sxx += dx * dx
        syy += dy * dy
    denom = math.sqrt(sxx * syy)
    if denom == 0.0:
        return float("nan")
    return max(-1.0, min(1.0, sxy / denom))


def lstsq_householder(rows, y) -> list[float]:
    """Replacement for `np.linalg.lstsq(X, y)[0]` for a full-rank X (more rows than columns).

    lstsq calls LAPACK dgelsd, whose result depends on the LAPACK implementation and is not
    bitwise reproducible. Householder QR is numerically equivalent on full-rank problems (the
    condition number is not squared, unlike the normal equations) and is written as plain loops
    that the C++ port repeats operation by operation.
    """
    a = [list(map(float, r)) for r in rows]
    b = [float(v) for v in y]
    m = len(a)
    n = len(a[0]) if m else 0
    for k in range(n):
        norm2 = 0.0
        for i in range(k, m):
            norm2 += a[i][k] * a[i][k]
        norm = math.sqrt(norm2)
        if norm == 0.0:
            continue
        alpha = -norm if a[k][k] >= 0.0 else norm
        v = [0.0] * m
        v[k] = a[k][k] - alpha
        for i in range(k + 1, m):
            v[i] = a[i][k]
        vnorm2 = 0.0
        for i in range(k, m):
            vnorm2 += v[i] * v[i]
        if vnorm2 == 0.0:
            continue
        for j in range(k, n):
            dot = 0.0
            for i in range(k, m):
                dot += v[i] * a[i][j]
            f = 2.0 * dot / vnorm2
            for i in range(k, m):
                a[i][j] -= f * v[i]
        dot = 0.0
        for i in range(k, m):
            dot += v[i] * b[i]
        f = 2.0 * dot / vnorm2
        for i in range(k, m):
            b[i] -= f * v[i]
    beta = [0.0] * n
    for k in range(n - 1, -1, -1):
        s = b[k]
        for j in range(k + 1, n):
            s -= a[k][j] * beta[j]
        beta[k] = s / a[k][k] if a[k][k] != 0.0 else float("nan")
    return beta


def dot(a, b) -> float:
    """Replacement for `np.dot` on 1-D vectors: BLAS ddot adds in SIMD order, this adds left to right."""
    s = 0.0
    for x, y in zip(np.asarray(a, dtype=float).tolist(), np.asarray(b, dtype=float).tolist()):
        s += x * y
    return s


def ols_fit(x, y) -> tuple[float, float]:
    """(slope, intercept) of closed-form least squares; replacement for `np.polyfit(x, y, 1)`.

    The intercept is mean(y) - slope * mean(x); the fit is rebuilt as `slope * t + intercept`,
    which equals `np.polyval([slope, intercept], t)` (Horner scheme).
    """
    slope = ols_slope(x, y)
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    return slope, float(np.mean(ya)) - slope * float(np.mean(xa))
