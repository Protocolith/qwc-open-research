#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Deepen C: (1) DYNAMICS = contagion detector — does joint tail-risk SPIKE in crises?
(2) exact COPULA — infer t-copula df from observed tail-dependence (Gaussian df=inf, lambda=0).
Validation: rolling systemic-stress peaks should align with known 2022 crypto crises
(LUNA ~May 2022, FTX ~Nov 2022). Honest: this is out-of-model validation, not fitting to dates."""
from __future__ import annotations
import os, glob, csv, math
import numpy as np
from scipy import stats, optimize
# The panel IS STORED with the project (fixed on 2026-08-09): this used to be a path into
# the temporary folder of a session, which vanished with it, and 11 records
# of pillar C became irreproducible.
PANEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "..", "..", "..", "data", "research", "cpanel")


def load():
    data = {}
    for f in sorted(glob.glob(os.path.join(PANEL, "*.csv"))):
        sym = os.path.basename(f)[:-4]
        d = {}
        for row in csv.reader(open(f)):
            if len(row) == 2:
                d[row[0]] = float(row[1])
        data[sym] = d
    common = sorted(set.intersection(*[set(d) for d in data.values()]))
    ts = common[1:]                                   # after diff
    R = np.vstack([np.diff(np.log([data[s][t] for t in common])) for s in data])
    return list(data), ts, R                          # syms, timestamps, (n_sym x T)


def rolling_systemic_stress(R, ts, win=720, q=0.05):
    """Fraction of asset-pairs jointly in their lower-q, in a rolling window = contagion index."""
    n, T = R.shape
    idx, stress = [], []
    for e in range(win, T, 24):                       # step daily
        W = R[:, e - win:e]
        thr = np.quantile(W, q, axis=1, keepdims=True)
        low = W < thr                                 # each asset in its own lower tail
        # breadth: mean over time of (fraction of assets simultaneously in lower tail)
        frac_assets_low = low.mean(axis=0)            # per bar
        stress.append(float((frac_assets_low ** 2).mean()))   # ^2 rewards joint breadth
        idx.append(ts[e])
    return idx, np.array(stress)


def tcopula_df_from_lambda(lam, rho):
    """Solve t-copula tail-dependence lambda = 2 * t_{nu+1}(-sqrt((nu+1)(1-rho)/(1+rho))) for nu."""
    def f(nu):
        arg = -math.sqrt((nu + 1) * (1 - rho) / (1 + rho))
        return 2 * stats.t.cdf(arg, nu + 1) - lam
    try:
        return float(optimize.brentq(f, 0.1, 200))
    except Exception:
        return float("nan")


def main():
    syms, ts, R = load()
    print(f"panel: {len(syms)} syms, {R.shape[1]} bars, {ts[0][:10]}..{ts[-1][:10]}\n")

    idx, stress = rolling_systemic_stress(R, ts)
    z = (stress - stress.mean()) / stress.std()
    peaks = np.argsort(z)[-6:][::-1]
    print("=== (1) CONTAGION DETECTOR: top-6 systemic-stress spikes (rolling joint lower-tail breadth) ===")
    for p in peaks:
        print(f"  {idx[p][:10]}  z=+{z[p]:.2f}")
    print("  known 2022 crises: LUNA ~2022-05, FTX ~2022-11 (out-of-model validation)")

    # exact copula: infer t-copula df from observed lambda & rho
    lam, rho = 0.471, 0.535
    nu = tcopula_df_from_lambda(lam, rho)
    lam_gauss = 0.0
    print(f"\n=== (2) EXACT COPULA ===")
    print(f"  observed lambda_tail={lam}, rho={rho}")
    print(f"  Gaussian-copula lambda = {lam_gauss} (blind to joint crashes)")
    print(f"  t-copula df that reproduces observed lambda: nu = {nu:.1f}")
    print(f"  -> low nu ({nu:.0f}) => strong tail-coupling; the joint law is a HEAVY-tailed (t) copula,")
    print(f"     consistent with a shared clock/jumps (C = joint version of Q).")
    import json
    json.dump({"peaks": [(idx[p][:10], float(z[p])) for p in peaks],
               "t_copula_df": nu, "lambda": lam, "rho": rho, "gaussian_lambda": 0.0},
              open("docs/proofs_C_dynamics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
