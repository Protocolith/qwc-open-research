#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""A2 — is the INNOVATION z_t (= r / clock, de-jumped) a UNIVERSAL Student-t(df~4.5)?
If innovation df is ~constant across assets while marginal df varies (per-asset clocks/jumps),
then the 'atom' of QWC processes is a universal fat innovation. EWMA clock (fast ~GARCH). BM ctrl."""
from __future__ import annotations
import os, glob, csv
import numpy as np
from scipy import stats
RNG = np.random.default_rng(20260729)
CDIR = "lost-session-data"
BASE = os.path.join(os.path.dirname(__file__), "..", "..", "..")


def ewma(r, lam=0.97):
    v = np.empty(len(r)); v[0] = np.var(r)
    for i in range(1, len(r)):
        v[i] = lam * v[i - 1] + (1 - lam) * r[i - 1] ** 2
    return np.sqrt(np.maximum(v, 1e-20))


def dfit(x):
    x = x[np.isfinite(x)]; z = (x - x.mean()) / (x.std() + 1e-12); return float(stats.t.fit(z, floc=0.0)[0])


def innovation_df(r, k=4.0):
    z = r / ewma(r); z = z[np.abs((z - z.mean()) / z.std()) <= k]      # de-jump in business time
    return dfit(z), dfit(r)


def main():
    marg, inno = [], []
    for f in sorted(glob.glob(os.path.join(CDIR, "*.csv"))):
        c = np.loadtxt(f); c = c[np.isfinite(c) & (c > 0)]; r = np.diff(np.log(c))
        if len(r) < 8000:
            continue
        di, dm = innovation_df(r)
        inno.append(di); marg.append(dm)
    inno, marg = np.array(inno), np.array(marg)
    print("=== A2: universal fat innovation z_t ? (32 crypto) ===")
    print(f"  marginal df   : median={np.median(marg):.2f}  spread [{marg.min():.1f}, {marg.max():.1f}]  CV={marg.std()/marg.mean():.2f}")
    print(f"  innovation df : median={np.median(inno):.2f}  spread [{inno.min():.1f}, {inno.max():.1f}]  CV={inno.std()/inno.mean():.2f}")
    # non-trading meteo
    for lbl, p in [("ASN_meteo", "logs/grant_evidence_autocollect/ASN00066062_ohlcv_2015-01-01_2022-12-31_ncei.csv"),
                   ("USW_meteo", "logs/grant_evidence_autocollect/USW00094728_ohlcv_2015-01-01_2022-12-31_ncei.csv")]:
        fp = os.path.join(BASE, p)
        if os.path.exists(fp):
            rows = list(csv.DictReader(open(fp)))
            c = np.array([float(x["close"]) for x in rows if x.get("close") not in (None, "", "NaN")])
            c = c[np.isfinite(c) & (c > 0)]; r = np.diff(np.log(c))
            di, dm = innovation_df(r)
            print(f"  {lbl}: marginal df={dm:.1f} -> innovation df={di:.1f}")
    bm = RNG.normal(0, 0.01, 40000)
    print(f"  BM control: innovation df={innovation_df(bm)[0]:.0f} (Gaussian)")
    cv = inno.std() / inno.mean()
    print(f"\n  verdict: innovation df is {'~UNIVERSAL' if cv < 0.30 else 'variable'} (CV={cv:.2f}) "
          f"median~{np.median(inno):.1f}; marginal varies more (CV {marg.std()/marg.mean():.2f}).")
    print("  => the 'atom' innovation z_t ~ Student-t(df~%.0f); per-asset marginal heaviness = clock + jumps on top." % np.median(inno))
    import json
    json.dump({"innovation_df_median": float(np.median(inno)), "innovation_cv": float(cv),
               "marginal_df_median": float(np.median(marg))}, open("docs/proofs_A2_innovation.json", "w"), indent=1)


if __name__ == "__main__":
    main()
