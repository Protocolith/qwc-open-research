#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""FINAL knob: separate diffusion vs jumps, fit the clock p(v), then Q-SIMULATE.

A) Jump separation (threshold on local vol): jump variance fraction; then test that the
   CONTINUOUS part in business time (r_cont / sigma_local) is ~Gaussian (df -> large).
   => confirms 'BM in business time + jumps'.
B) Fit the clock: log-variance AR(1) (phi, sigma_eta) from BTC realized vol -> p(v).
   Fit jump rate lambda & jump scale from the separated jumps.
C) Q-SIMULATOR: generate ONE synthetic process  r = sqrt(v_t)*z + jump  with the fitted
   clock+jumps, run the full battery, and check it reproduces BTC's fingerprints
   simultaneously: df, dark, LB-clustering, Hurst H, multifractal width.
   If ONE process reproduces ALL -> the unified object Q is proven numerically.
"""
from __future__ import annotations
import os, sys, glob, csv
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src", "python"))
from neozork.qwc_v3.pricing import tail_dark_fraction        # noqa
from neozork.qwc_v3.diffusion import diffusion_exponent      # noqa
RNG = np.random.default_rng(20260728)
CDIR = "lost-session-data"
BASE = os.path.join(os.path.dirname(__file__), "..", "..", "..")


def rets_col(p):
    c = np.loadtxt(p); c = c[np.isfinite(c) & (c > 0)]; return np.diff(np.log(c))


def loo_sigma(r, w=25):
    a2 = r ** 2; n = len(r); s = np.empty(n); cs = np.concatenate([[0], np.cumsum(a2)])
    for i in range(n):
        lo, hi = max(0, i - w), min(n, i + w + 1)
        s[i] = np.sqrt(max((cs[hi] - cs[lo] - a2[i]) / max(hi - lo - 1, 1), 1e-20))
    return s


def dfit(x):
    x = x[np.isfinite(x)]; z = (x - x.mean()) / x.std(); return float(stats.t.fit(z, floc=0.0)[0])


def lb_r2(x, lag=20):
    a = x ** 2 - np.mean(x ** 2); den = np.sum(a * a); n = len(x)
    return n * (n + 2) * sum((np.sum(a[k:] * a[:-k]) / den) ** 2 / (n - k) for k in range(1, lag + 1))


def mf_width(r, qs=(-3, -2, -1, 0.5, 1, 2, 3), taus=(1, 2, 4, 8, 16, 32)):
    P = np.cumsum(r); hq = []
    for q in qs:
        Sq = []
        for t in taus:
            d = np.abs(P[t:] - P[:-t]); d = d[d > 0]
            Sq.append(np.mean(d ** q) if len(d) else np.nan)
        Sq = np.array(Sq); ok = np.isfinite(Sq) & (Sq > 0)
        if ok.sum() >= 3:
            hq.append(np.polyfit(np.log(np.array(taus)[ok]), np.log(Sq[ok]), 1)[0] / q)
    return float(max(hq) - min(hq)) if len(hq) > 2 else float("nan")


def fingerprint(r, label):
    return {"label": label, "df": round(dfit(r), 2),
            "dark": round(tail_dark_fraction(r, 0.01)["dark_fraction"], 3),
            "lb_r2": round(lb_r2(r), 0),
            "H": round(diffusion_exponent(r) or float("nan"), 3),
            "mf_width": round(mf_width(r), 2)}


def separate_jumps(r, k=4.0):
    sig = loo_sigma(r)
    is_jump = np.abs(r) > k * sig
    jvar = np.sum(r[is_jump] ** 2) / np.sum(r ** 2)
    cont = r.copy(); cont[is_jump] = 0.0                      # continuous part
    cont_bt = (r / sig)[~is_jump]                             # business-time continuous
    return is_jump, jvar, cont, cont_bt, sig


def main():
    # ---- A) jump separation across crypto ----
    print("=== A) Jump separation (threshold k=4·local vol) ===")
    jfracs, df_contbt = [], []
    for f in sorted(glob.glob(os.path.join(CDIR, "*.csv"))):
        r = rets_col(f)
        if len(r) < 5000:
            continue
        _, jvar, _, cont_bt, _ = separate_jumps(r)
        jfracs.append(jvar); df_contbt.append(dfit(cont_bt))
    print("jump variance fraction: median=%.1f%% [%.1f, %.1f]" %
          (100 * np.median(jfracs), 100 * min(jfracs), 100 * max(jfracs)))
    print("df of CONTINUOUS part in business time: median=%.1f (raw was ~2.3) -> toward Gaussian?"
          % np.median(df_contbt))

    # ---- B) fit clock (log-var AR1) + jumps from BTC ----
    btc = rets_col(os.path.join(CDIR, "BTCUSDT.csv"))
    is_j, jvar, cont, cont_bt, sig = separate_jumps(btc)
    h = np.log(sig ** 2)
    phi = float(np.corrcoef(h[1:], h[:-1])[0, 1])
    mu_h = float(h.mean()); sig_eta = float(np.std(h[1:] - phi * h[:-1]))
    lam = float(is_j.mean()); jscale = float(np.std(btc[is_j])) if is_j.any() else 0.0
    print("\n=== B) Fitted clock (BTC): log-var AR(1) phi=%.3f sig_eta=%.3f | jumps lam=%.4f scale=%.4f ==="
          % (phi, sig_eta, lam, jscale))

    # ---- C) Q-SIMULATOR ----
    n = len(btc)
    h_sim = np.empty(n); h_sim[0] = mu_h
    eta = RNG.normal(0, sig_eta, n)
    for t in range(1, n):
        h_sim[t] = mu_h + phi * (h_sim[t - 1] - mu_h) + eta[t]
    v = np.exp(h_sim)
    r_cont = np.sqrt(v) * RNG.normal(0, 1, n)
    jump = (RNG.random(n) < lam) * RNG.normal(0, jscale, n)
    r_sim = r_cont + jump

    print("\n=== C) Q-SIMULATOR vs BTC actual (one process must match ALL) ===")
    fp_btc = fingerprint(btc, "BTC actual")
    fp_sim = fingerprint(r_sim, "Q-sim")
    fp_bm = fingerprint(RNG.normal(0, btc.std(), n), "BM control")
    keys = ["df", "dark", "lb_r2", "H", "mf_width"]
    print("%-12s " % "metric" + " ".join("%9s" % k for k in keys))
    for fp in (fp_btc, fp_sim, fp_bm):
        print("%-12s " % fp["label"] + " ".join("%9s" % fp[k] for k in keys))
    ok = (abs(fp_sim["df"] - fp_btc["df"]) < 1.2 and abs(fp_sim["dark"] - fp_btc["dark"]) < 0.08
          and fp_sim["lb_r2"] > 500 and abs(fp_sim["H"] - fp_btc["H"]) < 0.08
          and abs(fp_sim["mf_width"] - fp_btc["mf_width"]) < 2.0)
    print("\nUNITY VERDICT: %s" % ("PASS — one object Q reproduces df, dark, clustering, H, multifractal together"
                                   if ok else "PARTIAL — some fingerprints match, refine clock/jump params"))


if __name__ == "__main__":
    main()
