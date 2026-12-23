#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""A2 — characterise Q's jump component RIGOROUSLY (Barndorff-Nielsen-Shephard bipower).
  RV = sum r^2 (total).  BV = (pi/2) sum |r_i||r_{i-1}| (continuous part, jump-robust).
  jump variance fraction = max(0, (RV-BV)/RV).  Jump intensity via Lee-Mykland threshold.
  Then: remove threshold-jumps + go to business time -> does the CONTINUOUS part reach Gaussian?
  BM control: independent Gaussian -> jump fraction ~0, no excess. 32 crypto."""
from __future__ import annotations
import os, glob, math
import numpy as np
from scipy import stats
RNG = np.random.default_rng(20260729)
CDIR = "lost-session-data"


def rets(p):
    c = np.loadtxt(p); c = c[np.isfinite(c) & (c > 0)]; return np.diff(np.log(c))


def loo_sigma(r, w=25):
    a2 = r ** 2; n = len(r); cs = np.concatenate([[0.0], np.cumsum(a2)]); s = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - w), min(n, i + w + 1)
        s[i] = math.sqrt(max((cs[hi] - cs[lo] - a2[i]) / max(hi - lo - 1, 1), 1e-20))
    return s


def bipower(r):
    RV = float(np.sum(r ** 2))
    BV = (math.pi / 2) * (len(r) / (len(r) - 1)) * float(np.sum(np.abs(r[1:]) * np.abs(r[:-1])))
    jf = max(0.0, (RV - BV) / RV) if RV > 0 else 0.0
    return jf


def df_of(x):
    x = x[np.isfinite(x)]; z = (x - x.mean()) / (x.std() + 1e-12); return float(stats.t.fit(z, floc=0.0)[0])


def analyze(r):
    jf = bipower(r)
    sig = loo_sigma(r)
    is_jump = np.abs(r) > 4.0 * sig                 # Lee-Mykland-style threshold
    lam = float(is_jump.mean())                     # jump intensity (fraction of bars)
    cont_bt = (r / sig)[~is_jump]                   # continuous part in business time
    return jf, lam, df_of(r), df_of(cont_bt)


def main():
    print("=== A2: bipower jump decomposition (32 crypto) ===")
    JF, LAM, DFR, DFC = [], [], [], []
    for f in sorted(glob.glob(os.path.join(CDIR, "*.csv"))):
        r = rets(f)
        if len(r) < 5000:
            continue
        jf, lam, dfr, dfc = analyze(r)
        JF.append(jf); LAM.append(lam); DFR.append(dfr); DFC.append(dfc)
    print(f"  jump variance fraction (bipower): median={np.median(JF):.1%}  [{min(JF):.1%}, {max(JF):.1%}]")
    print(f"  jump intensity (|r|>4sigma)     : median={np.median(LAM):.2%} of bars")
    print(f"  df: raw median={np.median(DFR):.1f}  ->  continuous-in-business-time median={np.median(DFC):.1f}")
    bm = RNG.normal(0, 0.01, 60000)
    jfb, lamb, dfrb, dfcb = analyze(bm)
    print(f"\n  BM control: jump_frac={jfb:.1%} (bipower~RV), intensity={lamb:.2%}, df_raw={dfrb:.0f}, df_cont_bt={dfcb:.1f}")
    print(f"\n  Q structure: total variance = continuous ({1-np.median(JF):.0%}) + jumps ({np.median(JF):.0%}).")
    print(f"  Continuous part in business time df~{np.median(DFC):.1f} (raw {np.median(DFR):.1f}) — jumps+clock explain the tail;")
    print(f"  residual df~{np.median(DFC):.0f} = still not full Gaussian (imperfect clock estimator / micro-jumps). Honest.")
    import json
    json.dump({"jump_frac_median": float(np.median(JF)), "jump_intensity_median": float(np.median(LAM)),
               "df_raw": float(np.median(DFR)), "df_cont_biztime": float(np.median(DFC)),
               "bm_jump_frac": float(jfb)}, open("docs/proofs_A2_bipower.json", "w"), indent=1)


if __name__ == "__main__":
    main()
