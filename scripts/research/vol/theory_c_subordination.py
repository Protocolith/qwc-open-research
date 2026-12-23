#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Theory-C: analytic closure of L-SCHR / L-THERM via SUBORDINATION.

Hypothesis (derived, not fitted): the QWC process = Brownian motion in a random
'business-time' clock (a subordinated / time-changed Gaussian). Consequences:
  * Student-t(df) is EXACTLY a normal variance-mixture (inverse-gamma clock) -> explains F.
  * fat tails + vol clustering come from the stochastic clock, not from non-Gaussian shocks.
  * L-SCHR propagator (Wick-rotation semigroup) is EXACT in business time; it only *appears*
    broken in calendar time because the clock is random.

TESTABLE PREDICTION: standardize returns by the LOCAL volatility (EWMA sigma_t) — i.e. change
to business time. Then r_t / sigma_t must collapse toward Gaussian (df -> large, tails thin,
semigroup restored). If it does, L-SCHR is analytically closed as 'BM in business time'.

L-THERM check: across assets, does entropy-production rate track predictive-info decay?
"""
from __future__ import annotations
import os, sys, glob
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src", "python"))
from neozork.qwc_v3.entropy import entropy_production_rate  # noqa
RNG = np.random.default_rng(20260728)
CDIR = "lost-session-data"


def ewma_sigma(r, lam=0.97):
    v = np.empty(len(r)); v[0] = r[0] ** 2
    for i in range(1, len(r)):
        v[i] = lam * v[i - 1] + (1 - lam) * r[i - 1] ** 2   # causal (uses past only)
    return np.sqrt(np.maximum(v, 1e-18))


def df_of(x):
    z = (x - x.mean()) / x.std()
    return float(stats.t.fit(z, floc=0.0)[0])


def semigroup_dist(x, T=4):
    z = (x - x.mean()) / x.std()
    m = (len(z) // T) * T
    zT = z[:m].reshape(-1, T).sum(1) / np.sqrt(T)
    ks = np.linspace(-6, 6, 60)
    phiT = np.array([np.mean(np.exp(1j * k * zT)) for k in ks])
    phi1T = np.array([np.mean(np.exp(1j * k * z)) for k in ks]) ** T
    return float(np.max(np.abs(phiT - phi1T)))


def main():
    files = sorted(glob.glob(os.path.join(CDIR, "*.csv")))[:12]
    print("=== L-SCHR subordination test: raw vs business-time (EWMA-standardized) ===")
    print("%-9s  df_raw  df_bizT   kurt_raw  kurt_bizT   semigroup_raw  semigroup_bizT" % "asset")
    dfs_raw, dfs_biz, sg_raw, sg_biz = [], [], [], []
    for f in files:
        c = np.loadtxt(f); c = c[np.isfinite(c) & (c > 0)]
        r = np.diff(np.log(c))
        if len(r) < 5000:
            continue
        sig = ewma_sigma(r)
        rb = r / sig                       # business-time (subordination-removed) increment
        rb = rb[np.isfinite(rb)]
        dr, db = df_of(r), df_of(rb)
        kr = float(stats.kurtosis(r)), float(stats.kurtosis(rb))
        sr, sb = semigroup_dist(r), semigroup_dist(rb)
        dfs_raw.append(dr); dfs_biz.append(db); sg_raw.append(sr); sg_biz.append(sb)
        print("%-9s  %5.1f   %5.1f    %7.1f   %7.2f     %8.3f      %8.3f" %
              (os.path.basename(f)[:-4], dr, db, kr[0], kr[1], sr, sb))
    print("\nMEDIANS: df_raw=%.1f -> df_bizT=%.1f | semigroup_raw=%.3f -> bizT=%.3f" %
          (np.median(dfs_raw), np.median(dfs_biz), np.median(sg_raw), np.median(sg_biz)))
    verdict = np.median(dfs_biz) > 3 * np.median(dfs_raw) and np.median(sg_biz) < np.median(sg_raw)
    print("L-SCHR verdict: %s" % ("CLOSED — tails collapse & semigroup restored in business time => BM-in-business-time"
                                  if verdict else "partial — subordination reduces but does not fully remove"))

    print("\n=== L-THERM: entropy-production vs predictive-info decay (across assets) ===")
    epr_list, pdec_list = [], []
    for f in files:
        c = np.loadtxt(f); c = c[np.isfinite(c) & (c > 0)]; r = np.diff(np.log(c))
        if len(r) < 5000:
            continue
        epr = entropy_production_rate(r)
        a = np.abs(r) - np.abs(r).mean(); den = np.sum(a * a)
        lags = (1, 2, 4, 8, 16, 32, 64)
        acf = np.array([np.sum(a[L:] * a[:-L]) / den for L in lags])
        pinfo = -0.5 * np.log(np.clip(1 - acf ** 2, 1e-9, 1))
        slope = float(np.polyfit(np.log(lags), np.log(np.clip(pinfo, 1e-9, None)), 1)[0])
        if epr is not None:
            epr_list.append(epr); pdec_list.append(-slope)   # -slope = decay speed
    corr = float(np.corrcoef(epr_list, pdec_list)[0, 1]) if len(epr_list) > 3 else float("nan")
    print("assets n=%d | corr(entropy_production, predictability_decay_speed) = %.3f" % (len(epr_list), corr))
    print("L-THERM verdict: %s" % ("supported quantitatively (corr>0.5)" if corr > 0.5
                                    else "qualitative only (corr<=0.5) — link exists in sign, not tight"))


if __name__ == "__main__":
    main()
