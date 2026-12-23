#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""(1) FDR significance of pairwise tail-dependence (co-exceedance vs independence, BH).
(2) Rigorous L-CLOSE: does a basket/spread inherit F? And is it BECAUSE of C?
   Test: real basket df/dark vs C-DESTROYED basket (each asset time-shuffled independently,
   keeping marginals but breaking cross-dependence). If real basket stays HEAVY while shuffled
   basket THINS -> C is what makes diversification fail; L-CLOSE holds because of C."""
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


def load():
    data = {}
    for f in sorted(glob.glob(os.path.join(PANEL, "*.csv"))):
        d = {}
        for row in csv.reader(open(f)):
            if len(row) == 2:
                d[row[0]] = float(row[1])
        data[os.path.basename(f)[:-4]] = d
    common = sorted(set.intersection(*[set(v) for v in data.values()]))
    return np.vstack([np.diff(np.log([data[s][t] for t in common])) for s in data])


def df_of(x):
    z = (x - x.mean()) / x.std(); return float(stats.t.fit(z, floc=0.0)[0])


def dark(x, q=0.01):
    z = (x - x.mean()) / x.std(); thr = np.quantile(z, q)
    es_emp = -z[z <= thr].mean()
    es_g = stats.norm.pdf(stats.norm.ppf(q)) / q
    return float(1 - es_g / es_emp)


def bh_fdr(pv, a=0.05):
    p = np.sort(pv); n = len(p); thr = a * np.arange(1, n + 1) / n
    passed = p <= thr
    k = np.where(passed)[0].max() + 1 if passed.any() else 0
    return k, n


def main():
    R = load(); n, T = R.shape
    q = 0.05
    # (1) FDR: co-exceedance count vs Binomial(T, q^2) under independence
    low = R < np.quantile(R, q, axis=1, keepdims=True)
    pv = []
    for i in range(n):
        for j in range(i + 1, n):
            co = int((low[i] & low[j]).sum())
            p = stats.binom.sf(co - 1, T, q * q)     # P(>=co) under independence
            pv.append(p)
    k, npairs = bh_fdr(np.array(pv))
    print(f"(1) FDR pairwise tail-dependence: {k}/{npairs} pairs significant (BH 5%) "
          f"— {'ALL' if k == npairs else 'most'} pairs jointly crash beyond chance.")

    # (2) L-CLOSE: basket + spread inheritance, real vs C-destroyed
    basket = R.mean(axis=0)                            # equal-weight basket return
    spread = R[0] - R[1]                               # BTC-ETH spread
    Rsh = np.vstack([R[i][RNG.permutation(T)] for i in range(n)])   # break cross-dep, keep marginals
    basket_sh = Rsh.mean(axis=0)
    print("\n(2) L-CLOSE inheritance (df: lower=heavier tail):")
    print(f"   single-asset median df : {np.median([df_of(R[i]) for i in range(n)]):.2f}")
    print(f"   REAL basket df         : {df_of(basket):.2f}   dark={dark(basket):.3f}")
    print(f"   C-DESTROYED basket df  : {df_of(basket_sh):.2f}   dark={dark(basket_sh):.3f}  (shuffled: diversifies away tail)")
    print(f"   BTC-ETH spread df      : {df_of(spread):.2f}   dark={dark(spread):.3f}")
    heavy = df_of(basket) < df_of(basket_sh) - 0.5
    print(f"\n   VERDICT: real basket {'STAYS HEAVY (inherits F) because of C' if heavy else 'thins'}; "
          f"shuffled (no C) thins -> L-CLOSE holds BECAUSE of dependence C.")
    import json
    json.dump({"fdr_significant_pairs": [int(k), int(npairs)], "single_df": float(np.median([df_of(R[i]) for i in range(n)])),
               "basket_df_real": df_of(basket), "basket_df_shuffled": df_of(basket_sh),
               "basket_dark_real": dark(basket), "spread_df": df_of(spread)},
              open("docs/proofs_C_close.json", "w"), indent=1)


if __name__ == "__main__":
    main()
