#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Identify the exact clock marginal via the RETURN family it induces (subordination).

  clock v ~ inverse-gamma   => returns ~ Student-t          (symmetric, fat)
  clock v ~ inverse-Gaussian=> returns ~ NIG                (skew + fat, Levy)
  clock v ~ GIG             => returns ~ Generalized Hyperbolic (richest)
Fitting the return family is cleaner than fitting the noisy realized-variance directly.
Compare Student-t vs NIG vs GH by AIC on standardized returns across 32 crypto.
Best family => the clock marginal. BM control must pick ~Gaussian/none.
"""
from __future__ import annotations
import os, sys, glob, warnings
import numpy as np
from scipy import stats
warnings.filterwarnings("ignore")
RNG = np.random.default_rng(20260728)
CDIR = "lost-session-data"


def rets(p):
    c = np.loadtxt(p); c = c[np.isfinite(c) & (c > 0)]; r = np.diff(np.log(c))
    return (r - r.mean()) / r.std()


def aic(dist, z, name):
    try:
        par = dist.fit(z)
        ll = np.sum(dist.logpdf(z, *par))
        k = len(par)
        return {"name": name, "aic": float(2 * k - 2 * ll), "par": par}
    except Exception:
        return {"name": name, "aic": float("inf"), "par": None}


def best_family(z, with_gh=False):
    cand = [aic(stats.t, z, "Student-t"),
            aic(stats.norminvgauss, z, "NIG"),
            aic(stats.norm, z, "Gaussian")]
    if with_gh:
        cand.append(aic(stats.genhyperbolic, z, "GenHyperbolic"))
    cand = [c for c in cand if np.isfinite(c["aic"])]
    cand.sort(key=lambda c: c["aic"])
    return cand


def main():
    files = sorted(glob.glob(os.path.join(CDIR, "*.csv")))
    wins = {}
    rows = []
    for f in files:
        z = rets(f)
        if len(z) < 6000:
            continue
        # subsample for genhyperbolic speed/stability
        zs = z if len(z) < 40000 else z[:12000]
        c = best_family(zs)
        if not c:
            continue
        win = c[0]["name"]
        wins[win] = wins.get(win, 0) + 1
        aics = {x["name"]: round(x["aic"], 0) for x in c}
        rows.append((os.path.basename(f)[:-4], win, aics))
    print("=== Best return family by AIC (=> clock marginal) across %d crypto ===" % len(rows))
    for name, cnt in sorted(wins.items(), key=lambda x: -x[1]):
        print("  %-14s wins: %d/%d" % (name, cnt, len(rows)))
    print("\nper-asset (winner | AIC gap vs Student-t):")
    for nm, win, aics in rows[:16]:
        gap = round(aics.get("Student-t", 0) - aics.get(win, 0), 0)
        print("  %-9s %-14s  (t_aic=%s nig_aic=%s gh_aic=%s)" %
              (nm, win, aics.get("Student-t"), aics.get("NIG"), aics.get("GenHyperbolic")))
    # BM control
    bmz = RNG.normal(0, 1, 60000)
    cbm = best_family(bmz)
    print("\nBM control best family: %s (Gaussian expected)" % cbm[0]["name"])


if __name__ == "__main__":
    main()
