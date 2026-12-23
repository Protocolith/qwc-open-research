#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""A1 theory deepening — the SHAPE of C (dependence copula), honestly:
  (1) tail-dependence ASYMMETRY: lambda_lower (crash together) vs lambda_upper (rally together).
      If lambda_lower > lambda_upper -> downside contagion is stronger (Clayton-like); missed by
      correlation AND by a symmetric t-copula. Novel, product-relevant (systemic risk is one-sided).
  (2) direct t-copula df from Kendall's tau + observed lambda, cross-check the lambda-inferred nu~1.4.
  BM control = independent Gaussian panel: lambda_lower ~ lambda_upper ~ q (no asymmetry).
  Significance: bootstrap CI on (lambda_lower - lambda_upper).
"""
from __future__ import annotations
import os, glob, csv, math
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


def lam_lower(a, b, q=0.05):
    la = a < np.quantile(a, q); lb = b < np.quantile(b, q)
    return float((la & lb).sum() / la.sum()) if la.sum() else np.nan


def lam_upper(a, b, q=0.05):
    ua = a > np.quantile(a, 1 - q); ub = b > np.quantile(b, 1 - q)
    return float((ua & ub).sum() / ua.sum()) if ua.sum() else np.nan


def tcopula_df(lam, rho):
    def f(nu):
        arg = -math.sqrt((nu + 1) * (1 - rho) / (1 + rho))
        return 2 * stats.t.cdf(arg, nu + 1) - lam
    from scipy.optimize import brentq
    try:
        return float(brentq(f, 0.1, 200))
    except Exception:
        return float("nan")


def pairs(R, fn):
    n = R.shape[0]
    return np.array([fn(R[i], R[j]) for i in range(n) for j in range(i + 1, n)])


def main():
    R = load(); n, T = R.shape
    print(f"panel: {n} assets, {T} bars\n")
    low = pairs(R, lam_lower); up = pairs(R, lam_upper)
    tau = pairs(R, lambda a, b: stats.kendalltau(a, b)[0])
    rho = float(np.median([np.corrcoef(R[i], R[j])[0, 1] for i in range(n) for j in range(i + 1, n)]))
    print("=== (1) Tail-dependence ASYMMETRY (crypto) ===")
    print(f"  lambda_lower (crash together): median = {np.median(low):.3f}")
    print(f"  lambda_upper (rally together): median = {np.median(up):.3f}")
    print(f"  asymmetry (lower - upper)   : {np.median(low) - np.median(up):+.3f}")
    # bootstrap CI on the per-pair difference
    diff = low - up
    bs = np.array([np.median(diff[RNG.integers(0, len(diff), len(diff))]) for _ in range(2000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"  bootstrap 95%% CI of asymmetry: [{lo:+.3f}, {hi:+.3f}]  -> {'DOWNSIDE-SKEWED (significant)' if lo > 0 else 'symmetric'}")

    print("\n=== (2) Copula df cross-check ===")
    nu_low = tcopula_df(float(np.median(low)), rho)
    print(f"  rho(median)={rho:.3f}, Kendall tau(median)={np.median(tau):.3f}")
    print(f"  t-copula nu from lambda_lower: {nu_low:.1f}  (earlier lambda~0.47 gave ~1.4)")

    # BM control
    BM = RNG.normal(0, 1, (n, T))
    bl = pairs(BM, lam_lower); bu = pairs(BM, lam_upper)
    print(f"\n=== BM control (independent) ===")
    print(f"  lambda_lower={np.median(bl):.3f}  lambda_upper={np.median(bu):.3f}  asymmetry={np.median(bl)-np.median(bu):+.3f} (expect ~0, ~q)")
    import json
    json.dump({"lambda_lower": float(np.median(low)), "lambda_upper": float(np.median(up)),
               "asymmetry": float(np.median(low) - np.median(up)), "asym_ci": [float(lo), float(hi)],
               "tcopula_nu_lower": nu_low, "rho": rho,
               "bm_lower": float(np.median(bl)), "bm_upper": float(np.median(bu))},
              open("docs/proofs_C_copula_asymmetry.json", "w"), indent=1)


if __name__ == "__main__":
    main()
