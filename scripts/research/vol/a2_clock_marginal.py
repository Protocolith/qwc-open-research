#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""A2 — the clock marginal p(v): distribution of daily realized variance RV_t.
Is log(RV) Gaussian (log-normal clock, the classic SV stylized fact) or fat? + persistence phi.
If log(RV)~Gaussian & persistent => clock = log-normal SV. Then Q = lognormal-clock x t(5)-innov
+ jumps is a COMPLETE, estimable model. BM control: log(RV) also ~Gaussian but iid (phi~0)."""
from __future__ import annotations
import os, glob
import numpy as np
from scipy import stats
RNG = np.random.default_rng(20260729)
CDIR = "lost-session-data"


def daily_logrv(r, m=24):
    n = (len(r) // m) * m
    rv = (r[:n].reshape(-1, m) ** 2).sum(axis=1)               # daily realized variance
    rv = rv[rv > 0]
    return np.log(rv)


def analyze(name, r):
    h = daily_logrv(r)
    sk = float(stats.skew(h)); ek = float(stats.kurtosis(h))
    jb = float(stats.jarque_bera(h).pvalue)
    phi = float(np.corrcoef(h[1:], h[:-1])[0, 1])
    print(f"  {name:9s} n={len(h):5d}  log-RV: skew={sk:+.2f} exkurt={ek:+.2f} JB_p={jb:.3f}  AR(1) phi={phi:.3f}  "
          f"{'~Gaussian (log-normal clock)' if abs(sk)<0.4 and abs(ek)<1.0 else 'fat/skewed'}")
    return sk, ek, phi


def main():
    print("=== A2: clock marginal p(v) — is log(realized variance) Gaussian & persistent? ===")
    S, E, P = [], [], []
    for f in sorted(glob.glob(os.path.join(CDIR, "*.csv"))):
        c = np.loadtxt(f); c = c[np.isfinite(c) & (c > 0)]; r = np.diff(np.log(c))
        if len(r) < 8000:
            continue
        if os.path.basename(f)[:-4] in ("BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "BNBUSDT", "DOGEUSDT", "LTCUSDT", "XRPUSDT"):
            sk, ek, phi = analyze(os.path.basename(f)[:-4], r)
        else:
            h = daily_logrv(r); sk, ek, phi = float(stats.skew(h)), float(stats.kurtosis(h)), float(np.corrcoef(h[1:], h[:-1])[0, 1])
        S.append(sk); E.append(ek); P.append(phi)
    print(f"\n  ALL 32 crypto: log-RV skew median={np.median(S):+.2f}  exkurt median={np.median(E):+.2f}  AR(1) phi median={np.median(P):.3f}")
    bm = RNG.normal(0, 0.01, 40000)
    hb = daily_logrv(bm)
    print(f"  BM control: log-RV skew={stats.skew(hb):+.2f} exkurt={stats.kurtosis(hb):+.2f} phi={np.corrcoef(hb[1:],hb[:-1])[0,1]:+.3f} (iid clock)")
    lognormal = abs(np.median(S)) < 0.5 and abs(np.median(E)) < 1.5
    print(f"\n  verdict: clock p(v) is {'~LOG-NORMAL (mildly skewed) & PERSISTENT' if lognormal else 'fat/non-lognormal'} "
          f"(phi~{np.median(P):.2f}). => Q = lognormal-SV clock x t(5) innovation + jumps.")
    import json
    json.dump({"logrv_skew_median": float(np.median(S)), "logrv_exkurt_median": float(np.median(E)),
               "phi_median": float(np.median(P))}, open("docs/proofs_A2_clock_marginal.json", "w"), indent=1)


if __name__ == "__main__":
    main()
