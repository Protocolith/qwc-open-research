# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Discrete-time hazard (logistic, person-period), metrics (C^td, IBS, q90 coverage), cluster bootstrap."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from .pipeline import J


def time_basis(j: np.ndarray) -> np.ndarray:
    lj = np.log(j)
    return np.column_stack([lj, lj ** 2, np.minimum(j, 50) / 50.0])


def steps_event(T: np.ndarray):
    return np.minimum(T, J).astype(int), (T <= J)


class Hazard:
    def __init__(self, cols: list[int] | None):
        self.cols = cols  # feature column indices (None / [] -> time only)

    def _prep(self, X):
        Z = (X[:, self.cols] - self.mu) / self.sd if self.cols else np.zeros((len(X), 0))
        return np.clip(Z, -5, 5)

    def fit(self, X: np.ndarray, T: np.ndarray):
        if self.cols:
            self.mu = X[:, self.cols].mean(0); self.sd = X[:, self.cols].std(0) + 1e-12
        steps, ev = steps_event(T)
        Z = self._prep(X)
        tot = int(steps.sum())
        rep = np.repeat(np.arange(len(T)), steps)
        j = np.concatenate([np.arange(1, s + 1) for s in steps]).astype(float)
        y = np.zeros(tot, dtype=np.int8)
        last = np.cumsum(steps) - 1
        y[last[ev]] = 1
        A = np.column_stack([Z[rep], time_basis(j)])
        self.lr = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
        self.lr.fit(A, y)
        return self

    def survival(self, X: np.ndarray) -> np.ndarray:
        Z = self._prep(X)
        coef = self.lr.coef_[0]; b = self.lr.intercept_[0]
        d = Z.shape[1]
        base = time_basis(np.arange(1, J + 1, dtype=float)) @ coef[d:]
        lin = (Z @ coef[:d] if d else 0.0)
        lin = np.asarray(lin).reshape(-1, 1) if d else np.zeros((len(X), 1))
        h = 1.0 / (1.0 + np.exp(-(b + lin + base[None, :])))
        return np.cumprod(1.0 - h, axis=1)


# ------------------------------------------------------------------ metrics

def cstat_blocks(S: np.ndarray, T: np.ndarray, cl: np.ndarray, ncl: int):
    """Antolini C^td pair counts by (cluster_i, cluster_j): returns conc, comp matrices."""
    steps, ev = steps_event(T)
    conc = np.zeros((ncl, ncl)); comp = np.zeros((ncl, ncl))
    idx_by_cl = [np.where(cl == b)[0] for b in range(ncl)]
    for t in range(1, J + 1):  # events with T_i = t; comparable j: T_j > t (censored at J counts as T_j > J)
        ii = np.where(ev & (steps == t))[0]
        if len(ii) == 0:
            continue
        si = S[ii, t - 1]; ai = cl[ii]
        for b in range(ncl):
            jj = idx_by_cl[b]
            jj = jj[(steps[jj] > t) | ((~ev[jj]) & (steps[jj] == t))]
            if len(jj) == 0:
                continue
            sj = np.sort(S[jj, t - 1])
            lo = np.searchsorted(sj, si, "left"); hi = np.searchsorted(sj, si, "right")
            gt = len(sj) - hi
            val = gt + 0.5 * (hi - lo)       # concordant: S_i < S_j
            conc[:, b] += np.bincount(ai, weights=val, minlength=ncl)
            comp[:, b] += np.bincount(ai, minlength=ncl) * len(sj)
    return conc, comp


def cvalue(conc, comp, m=None):
    if m is None:
        return conc.sum() / comp.sum()
    return float(m @ conc @ m) / float(m @ comp @ m)


def ibs(S: np.ndarray, T: np.ndarray) -> float:
    steps, ev = steps_event(T)
    jj = np.arange(1, J + 1)[None, :]
    alive = (T[:, None] > jj).astype(float)   # 1[T>j]; censored (T>J) alive for all j<=J
    return float(np.mean((S - alive) ** 2))


def q90_coverage(S: np.ndarray, T: np.ndarray) -> float:
    below = S <= 0.1
    has = below.any(1)
    q = np.where(has, below.argmax(1) + 1, 10 ** 6)
    return float(np.mean(T <= q))


def bootstrap_delta(conc_a, comp_a, conc_b, comp_b, ncl, n=1000, seed=777):
    rng = np.random.default_rng(seed)
    out = np.empty(n)
    for r in range(n):
        m = np.bincount(rng.integers(0, ncl, ncl), minlength=ncl).astype(float)
        out[r] = cvalue(conc_a, comp_a, m) - cvalue(conc_b, comp_b, m)
    return out
