#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Measure C — the DEPENDENCE / COUPLING pillar (QWC = {F, Q, C}). Time-aligned panel.

Three honest measures (with BM control = 12 INDEPENDENT Gaussian RWs):
  1) CLOCK synchrony  : corr of log realized-vol across pairs (are business-times coupled?)
  2) CO-JUMPS         : fraction of jumps that are simultaneous vs independence expectation
  3) TAIL-DEPENDENCE  : lambda_tail = P(asset j in lower q | asset i in lower q); vs Gaussian & indep
Axes: mathematical (lambda_tail def), physical (common information flow=common clock),
algebraic (copula), numerical (compute), statistical (vs shuffled/independent). Honest.
"""
from __future__ import annotations
import os, glob, csv
import numpy as np
from scipy import stats
RNG = np.random.default_rng(20260729)
# The panel IS STORED with the project (fixed on 2026-08-09): this used to be a path into
# the temporary folder of a session, which vanished with it, and 11 records
# of pillar C became irreproducible.
PANEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "..", "..", "..", "data", "research", "cpanel")


def load_panel():
    data = {}
    for f in sorted(glob.glob(os.path.join(PANEL, "*.csv"))):
        sym = os.path.basename(f)[:-4]
        ts, cl = [], []
        for row in csv.reader(open(f)):
            if len(row) == 2:
                ts.append(row[0]); cl.append(float(row[1]))
        data[sym] = dict(zip(ts, cl))
    common = set.intersection(*[set(d) for d in data.values()])
    common = sorted(common)
    R = {}
    for sym, d in data.items():
        c = np.array([d[t] for t in common], float)
        R[sym] = np.diff(np.log(c))
    return R, len(common)


def loo_sigma(r, w=25):
    a2 = r ** 2; n = len(r); s = np.empty(n); cs = np.concatenate([[0], np.cumsum(a2)])
    for i in range(n):
        lo, hi = max(0, i - w), min(n, i + w + 1)
        s[i] = np.sqrt(max((cs[hi] - cs[lo] - a2[i]) / max(hi - lo - 1, 1), 1e-20))
    return s


def pairwise(fn, R):
    syms = list(R); vals = []
    for i in range(len(syms)):
        for j in range(i + 1, len(syms)):
            vals.append(fn(R[syms[i]], R[syms[j]]))
    return np.array([v for v in vals if v is not None and np.isfinite(v)])


def clock_corr(ri, rj):
    hi = np.log(loo_sigma(ri) ** 2); hj = np.log(loo_sigma(rj) ** 2)
    return float(np.corrcoef(hi, hj)[0, 1])


def cojump_ratio(ri, rj, k=4.0):
    ji = np.abs(ri) > k * loo_sigma(ri); jj = np.abs(rj) > k * loo_sigma(rj)
    pi, pj = ji.mean(), jj.mean()
    if pi == 0 or pj == 0:
        return None
    obs = (ji & jj).mean()
    return float(obs / (pi * pj))          # >1 => co-jumps beyond independence


def tail_dep(ri, rj, q=0.05):
    li = ri < np.quantile(ri, q); lj = rj < np.quantile(rj, q)
    denom = li.sum()
    return float((li & lj).sum() / denom) if denom else None   # lambda_tail; indep=q


def run(R, label):
    cc = pairwise(clock_corr, R)
    cj = pairwise(cojump_ratio, R)
    td = pairwise(lambda a, b: tail_dep(a, b, 0.05), R)
    ret = np.vstack([R[s] for s in R])
    lin = np.array([np.corrcoef(ret[i], ret[j])[0, 1]
                    for i in range(len(R)) for j in range(i + 1, len(R))])
    print(f"=== {label} ({len(R)} series) ===")
    print(f"  linear return corr : median={np.median(lin):+.3f}")
    print(f"  CLOCK synchrony    : median corr(log-vol)={np.median(cc):+.3f}  (BM~0)")
    print(f"  CO-JUMPS ratio     : median={np.median(cj):.2f}x independence  (BM~1)")
    print(f"  TAIL-DEP lambda    : median={np.median(td):.3f}  (indep={0.05}, so x{np.median(td)/0.05:.1f})")
    return dict(lin=float(np.median(lin)), clock=float(np.median(cc)),
                cojump=float(np.median(cj)), taildep=float(np.median(td)))


def main():
    R, n = load_panel()
    print(f"aligned panel: {len(R)} symbols, {n} timestamps\n")
    real = run(R, "REAL crypto")
    # BM control: independent Gaussian RWs, same shape
    m = len(next(iter(R.values())))
    BM = {f"BM{i}": RNG.normal(0, 0.01, m) for i in range(len(R))}
    print()
    bm = run(BM, "BM control (INDEPENDENT)")
    print("\n=== C VERDICT ===")
    print(f"  clock synchrony  {real['clock']:+.2f} vs BM {bm['clock']:+.2f}  -> {'COUPLED' if real['clock']>0.1 else 'weak'}")
    print(f"  co-jumps         {real['cojump']:.1f}x vs BM {bm['cojump']:.1f}x -> {'CO-JUMP RISK' if real['cojump']>1.5 else 'none'}")
    print(f"  tail-dependence  {real['taildep']:.3f} vs BM {bm['taildep']:.3f} (indep 0.05) -> {'TAIL-COUPLED (crashes together)' if real['taildep']>0.1 else 'weak'}")
    import json
    json.dump({"real": real, "bm": bm, "n_series": len(R), "n_obs": n},
              open(os.path.join(os.path.dirname(__file__), "..", "..", "..", "docs", "proofs_C_dependence.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
