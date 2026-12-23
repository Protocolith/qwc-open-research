# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""L-INFO & L-MFRAC — real information-theoretic / multifractal functionals of F.

⚠️ Correction 2026-09-13: ``predictable_information`` > 0 does NOT mean extractable
directional structure. A GARCH(1,1) martingale — direction unpredictable by construction —
gives ~0.036 bits, the same as crypto 1h. Use ``directional_information`` (sign of the next
increment) and ``magnitude_information`` (|r|) to separate the two; see docs/proofs/hist/L-INFO.json.

L-INFO: the Shannon **predictable information** — excess mutual information I(x_t ; x_{t+T})
above a shuffle baseline (in bits). It is the *ceiling of predictability*: no forecaster can
extract more than this. ≈0 ⇒ efficient / martingale (no free alpha); >0 ⇒ structured.

L-MFRAC: the MF-DFA singularity width Δh = h(-q)−h(+q). ≈0 ⇒ monofractal (a plain random
walk); >0 ⇒ multifractal (multiscale volatility structure). These are real formulas — Shannon
mutual information and multifractal detrended fluctuation analysis — not analogies.
"""
from __future__ import annotations

import numpy as np

from ._numeric import ols_fit, ols_slope


def _mi_bits(a: np.ndarray, b: np.ndarray, bins: int = 12) -> float:
    a = np.asarray(a, float); b = np.asarray(b, float)
    a = (a - a.mean()) / (a.std() + 1e-12); b = (b - b.mean()) / (b.std() + 1e-12)
    ea = np.quantile(a, np.linspace(0, 1, bins + 1)); eb = np.quantile(b, np.linspace(0, 1, bins + 1))
    ea[0] -= 1e-9; eb[0] -= 1e-9
    H, _, _ = np.histogram2d(a, b, bins=[ea, eb]); P = H / H.sum()
    Pa = P.sum(1, keepdims=True); Pb = P.sum(0, keepdims=True)
    nz = P > 0
    return float(np.sum(P[nz] * np.log2(P[nz] / (Pa @ Pb)[nz])))


def mutual_information_bits(a: np.ndarray, b: np.ndarray, bins: int = 12) -> float:
    """Public name of `_mi_bits`: I(a ; b) in bits, bins x bins quantile cells (D18)."""
    return _mi_bits(a, b, bins)


def predictable_information(increments: np.ndarray, horizon: int = 1, *, bins: int = 12,
                           shuffles: int = 5, seed: int = 0) -> float:
    """Excess mutual information I(r_t ; r_{t+T}) minus a shuffle baseline, in bits (the
    debiased predictability ceiling). Returns 0.0-ish for an efficient (martingale) series."""
    r = np.asarray(increments, float); r = r[np.isfinite(r)]
    if len(r) <= horizon + 500:
        return float("nan")
    a, b = r[:-horizon], r[horizon:]
    obs = _mi_bits(a, b, bins)
    rng = np.random.default_rng(seed)
    base = float(np.mean([_mi_bits(a, rng.permutation(b), bins) for _ in range(shuffles)]))
    return obs - base


def _mi_bits_vs_labels(a: np.ndarray, labels: np.ndarray, bins: int = 12) -> float:
    """I(a ; label) in bits: a in quantile bins, label is a discrete mark."""
    a = np.asarray(a, float)
    edges = np.quantile(a, np.linspace(0, 1, bins + 1)); edges[0] -= 1e-9
    ia = np.clip(np.searchsorted(edges, a, side="left") - 1, 0, bins - 1)
    _, il = np.unique(labels, return_inverse=True)
    P = np.zeros((bins, int(il.max()) + 1))
    np.add.at(P, (ia, il), 1.0)
    P /= P.sum()
    Pa = P.sum(1, keepdims=True); Pb = P.sum(0, keepdims=True)
    nz = P > 0
    return float(np.sum(P[nz] * np.log2(P[nz] / (Pa @ Pb)[nz])))


def directional_information(increments: np.ndarray, horizon: int = 1, *, bins: int = 12,
                            shuffles: int = 5, seed: int = 0) -> float:
    """I(r_t ; sign r_{t+T}) minus a shuffled baseline, in bits: information about DIRECTION.

    Correction of 2026-09-13 to L-INFO. ``predictable_information`` measures all dependence between
    neighbouring increments, including volatility clustering. For GARCH(1,1) the direction is
    unpredictable by construction, yet ``predictable_information`` gives about 0.036 bits, the same
    as crypto at 1h. This function isolates the part usable for a directional bet: for a martingale
    it must be about 0 whatever the memory of the variance.
    """
    r = np.asarray(increments, float); r = r[np.isfinite(r)]
    if len(r) <= horizon + 500:
        return float("nan")
    a, b = r[:-horizon], r[horizon:]
    keep = b != 0
    a, lab = a[keep], np.sign(b[keep])
    obs = _mi_bits_vs_labels(a, lab, bins)
    rng = np.random.default_rng(seed)
    base = float(np.mean([_mi_bits_vs_labels(a, rng.permutation(lab), bins)
                          for _ in range(shuffles)]))
    return obs - base


def magnitude_information(increments: np.ndarray, horizon: int = 1, *, bins: int = 12,
                          shuffles: int = 5, seed: int = 0) -> float:
    """I(|r_t| ; |r_{t+T}|) minus a shuffled baseline, in bits: information about MAGNITUDE."""
    r = np.asarray(increments, float); r = r[np.isfinite(r)]
    if len(r) <= horizon + 500:
        return float("nan")
    return predictable_information(np.abs(r), horizon, bins=bins, shuffles=shuffles, seed=seed)


def predictability_half_life(increments: np.ndarray,
                             lags=(1, 2, 3, 5, 8, 13, 21, 34), **kw) -> int | None:
    """The horizon (in bars) at which the predictable information falls to half of its lag-1
    value — how long extractable signal persists. None if there is no signal at lag 1."""
    r = np.asarray(increments, float); r = r[np.isfinite(r)]
    vals = [(T, max(predictable_information(r, T, **kw), 0.0)) for T in lags if T < len(r) // 20]
    if not vals or vals[0][1] <= 1e-3:
        return None
    half = vals[0][1] / 2.0
    for T, v in vals:
        if v <= half:
            return int(T)
    return int(vals[-1][0])       # still above half at the last measured lag


def multifractal_width(series: np.ndarray, qs=(-4, -2, 2, 4),
                       scales=(16, 32, 64, 128, 256, 512)) -> float | None:
    """MF-DFA singularity width Δh = h(min q) − h(max q). None if the fit is unstable."""
    x = np.asarray(series, float); x = x[np.isfinite(x)]
    Y = np.cumsum(x - np.mean(x))
    S, Fq = [], {q: [] for q in qs}
    for s in scales:
        if s >= len(Y) // 4:
            continue
        nseg = len(Y) // s
        F2 = []
        for i in range(nseg):
            seg = Y[i * s:(i + 1) * s]; t = np.arange(s)
            slope, intercept = ols_fit(t, seg)            # not polyfit: see _numeric
            F2.append(np.mean((seg - (slope * t + intercept)) ** 2))
        F2 = np.array(F2); F2 = F2[F2 > 0]
        if len(F2) < 4:
            continue
        S.append(np.log(s))
        for q in qs:
            Fq[q].append(np.log(np.mean(F2 ** (q / 2)) ** (1 / q)))
    if len(S) < 4:
        return None
    h = {q: ols_slope(S, Fq[q]) for q in qs}
    w = h[min(qs)] - h[max(qs)]
    return w if np.isfinite(w) else None
