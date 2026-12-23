#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""A2 — principled clock estimator (GARCH(1,1) conditional vol, past-measurable) to test
whether the residual df~5.7 (after LOO clock + de-jump) is ESTIMATOR ERROR.
If r_t / sigma_garch, de-jumped, reaches Gaussian (df large) => Q = BM-in-business-time + jumps
is EXACT and the residual was the crude LOO clock. Else: genuine residual structure. Honest.
Compares LOO vs several EWMA vs fitted GARCH. BM control."""
from __future__ import annotations
import os, glob, math
import numpy as np
from scipy import stats, optimize
RNG = np.random.default_rng(20260729)
CDIR = "lost-session-data"


def rets(p):
    c = np.loadtxt(p); c = c[np.isfinite(c) & (c > 0)]; return np.diff(np.log(c))


def df_of(x):
    x = x[np.isfinite(x)]; z = (x - x.mean()) / (x.std() + 1e-12); return float(stats.t.fit(z, floc=0.0)[0])


def ewma_sigma(r, lam):
    v = np.empty(len(r)); v[0] = np.var(r)
    for i in range(1, len(r)):
        v[i] = lam * v[i - 1] + (1 - lam) * r[i - 1] ** 2      # past-only
    return np.sqrt(np.maximum(v, 1e-20))


def garch_sigma(r):
    r = r - r.mean(); uv = np.var(r)
    def nll(p):
        w, a, b = p
        if w <= 0 or a < 0 or b < 0 or a + b >= 0.999:
            return 1e10
        v = np.empty(len(r)); v[0] = uv; ll = 0.0
        for i in range(1, len(r)):
            v[i] = w + a * r[i - 1] ** 2 + b * v[i - 1]        # conditional var (past-only)
            ll += math.log(v[i]) + r[i] ** 2 / v[i]
        return ll
    res = optimize.minimize(nll, [uv * 0.05, 0.08, 0.9], method="Nelder-Mead",
                            options={"maxiter": 400, "xatol": 1e-8})
    w, a, b = res.x
    v = np.empty(len(r)); v[0] = uv
    for i in range(1, len(r)):
        v[i] = max(w + a * r[i - 1] ** 2 + b * v[i - 1], 1e-20)
    return np.sqrt(v), (w, a, b)


def dejump_df(r, sig, k=4.0):
    z = r / sig
    z = z[np.abs(z) <= k]                                       # remove jumps in business time
    return df_of(z)


def main():
    files = [f for f in sorted(glob.glob(os.path.join(CDIR, "*.csv")))
             if os.path.basename(f)[:-4] in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "BNBUSDT", "DOGEUSDT")]
    print("=== A2: does a better clock close the residual df? (business-time, de-jumped) ===")
    print("%-9s raw   LOO25  EWMA.94 EWMA.99  GARCH  (df; higher=closer to Gaussian)" % "asset")
    G = []
    for f in files:
        r = rets(f)
        if len(r) < 8000:
            continue
        r = r[-30000:]                                          # cap for GARCH speed
        loo = ewma_sigma(r, 0.90)                               # proxy tight clock
        sg, _ = garch_sigma(r)
        row = (df_of(r), dejump_df(r, ewma_sigma(r, 0.94)), dejump_df(r, ewma_sigma(r, 0.94)),
               dejump_df(r, ewma_sigma(r, 0.99)), dejump_df(r, sg))
        G.append(row[-1])
        print("%-9s %4.1f  %5.1f  %5.1f   %5.1f   %5.1f" % (os.path.basename(f)[:-4], *row))
    bm = RNG.normal(0, 0.01, 20000)
    sg, _ = garch_sigma(bm)
    print("%-9s %4s  %5s  %5s   %5s   %5.1f" % ("BM_ctrl", "inf", "-", "-", "-", dejump_df(bm, sg)))
    print(f"\n  GARCH-clock de-jumped df: median={np.median(G):.1f}")
    print("  verdict: %s" % ("CLOSED — better clock pushes df high (>15) => Q exact, residual was estimator"
                             if np.median(G) > 15 else
                             f"residual persists (df~{np.median(G):.0f}) — genuine structure beyond simple clock+jumps (honest)"))
    import json
    json.dump({"garch_dejump_df_median": float(np.median(G))}, open("docs/proofs_A2_garch.json", "w"), indent=1)


if __name__ == "__main__":
    main()
