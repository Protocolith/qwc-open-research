#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""THE experiment: the 'business-time clock v_t' knob — closes the open theory at once.

Chain under test (Monroe -> BM -> martingale -> multifractal -> F):
  A1 martingale (proven) => Monroe's theorem => X = BM in a random clock tau (v_t).
  If the QWC process is truly 'BM in business time', then dividing returns by the LOCAL
  volatility (going to business time) must, simultaneously:
    (1) collapse the fat tail toward Gaussian (df -> large)           [F <- clock]
    (2) remove volatility clustering (Ljung-Box on rb^2 -> white)     [L-DISP <- clock]
    (3) collapse the MULTIFRACTAL width toward 0 (monofractal)        [L-MFRAC <- clock]
  If all three collapse, the whole non-Gaussian/multifractal structure IS the clock, and
  L-SCHR (Gaussian propagator in business time) is closed; F-laws unify under one object.

Honesty: the clock must NOT include r_t itself (else trivial). Two causal/LOO clocks used.
BM control must show NO collapse-to-do (already Gaussian/monofractal). 32 crypto + 3 meteo.
"""
from __future__ import annotations
import os, sys, glob, csv, math
import numpy as np
from scipy import stats

RNG = np.random.default_rng(20260728)
CDIR = "lost-session-data"
BASE = os.path.join(os.path.dirname(__file__), "..", "..", "..")


def rets_col(path):
    c = np.loadtxt(path); c = c[np.isfinite(c) & (c > 0)]; return np.diff(np.log(c))


def rets_ohlcv(path):
    rows = list(csv.DictReader(open(path)))
    c = np.array([float(r["close"]) for r in rows if r.get("close") not in (None, "", "NaN")])
    c = c[np.isfinite(c) & (c > 0)]; return np.diff(np.log(c))


def ewma_sigma(r, lam=0.94):
    v = np.empty(len(r)); v[0] = r[0] ** 2
    for i in range(1, len(r)):
        v[i] = lam * v[i - 1] + (1 - lam) * r[i - 1] ** 2   # causal: past only
    return np.sqrt(np.maximum(v, 1e-20))


def loo_sigma(r, w=25):
    """Local vol from a centered window EXCLUDING the point itself (leave-one-out)."""
    a2 = r ** 2; n = len(r); s = np.empty(n)
    csum = np.concatenate([[0], np.cumsum(a2)])
    for i in range(n):
        lo, hi = max(0, i - w), min(n, i + w + 1)
        tot = csum[hi] - csum[lo] - a2[i]
        cnt = (hi - lo) - 1
        s[i] = math.sqrt(max(tot / max(cnt, 1), 1e-20))
    return s


def df_of(x):
    x = x[np.isfinite(x)]; z = (x - x.mean()) / x.std()
    return float(stats.t.fit(z, floc=0.0)[0])


def lb_r2(x, lag=20):
    a = x ** 2 - np.mean(x ** 2); den = np.sum(a * a); n = len(x); s = 0.0
    for k in range(1, lag + 1):
        s += (np.sum(a[k:] * a[:-k]) / den) ** 2 / (n - k)
    return n * (n + 2) * s


def mf_width(r, qs=(-3, -2, -1, 0.5, 1, 2, 3), taus=(1, 2, 4, 8, 16, 32)):
    """Multifractal width from structure functions of the cumulative (price) path."""
    P = np.cumsum(r); hq = []
    for q in qs:
        Sq = []
        for t in taus:
            d = np.abs(P[t:] - P[:-t])
            d = d[d > 0]
            Sq.append(np.mean(d ** q) if len(d) else np.nan)
        Sq = np.array(Sq); ok = np.isfinite(Sq) & (Sq > 0)
        if ok.sum() < 3:
            continue
        zeta = np.polyfit(np.log(np.array(taus)[ok]), np.log(Sq[ok]), 1)[0]
        hq.append(zeta / q)
    return float(max(hq) - min(hq)) if len(hq) > 2 else float("nan")


def analyze(name, r):
    if len(r) < 1500:
        return None
    out = {"name": name, "n": len(r), "df_raw": df_of(r),
           "lb_raw": lb_r2(r), "mf_raw": mf_width(r)}
    for tag, sig in [("ew", ewma_sigma(r)), ("loo", loo_sigma(r))]:
        rb = r / sig; rb = rb[np.isfinite(rb)]
        out[f"df_{tag}"] = df_of(rb); out[f"lb_{tag}"] = lb_r2(rb); out[f"mf_{tag}"] = mf_width(rb)
    return out


def main():
    res = []
    for f in sorted(glob.glob(os.path.join(CDIR, "*.csv"))):
        a = analyze(os.path.basename(f)[:-4], rets_col(f))
        if a: res.append(a)
    ncrypto = len(res)
    for lbl, p in [("ASN_meteo", "logs/grant_evidence_autocollect/ASN00066062_ohlcv_2015-01-01_2022-12-31_ncei.csv"),
                   ("GME_meteo", "logs/grant_evidence_autocollect/GME00129634_ohlcv_2015-01-01_2022-12-31_ncei.csv"),
                   ("USW_meteo", "logs/grant_evidence_autocollect/USW00094728_ohlcv_2015-01-01_2022-12-31_ncei.csv")]:
        fp = os.path.join(BASE, p)
        if os.path.exists(fp):
            a = analyze(lbl, rets_ohlcv(fp))
            if a: res.append(a)
    bm = analyze("BM_control", RNG.normal(0, 0.005, 60000))

    def med(key, rows):
        v = [x[key] for x in rows if np.isfinite(x[key])]; return float(np.median(v)) if v else float("nan")
    crypto = res[:ncrypto]; meteo = res[ncrypto:]
    print("=== CLOCK EXPERIMENT: raw -> business-time (EWMA & leave-one-out) ===")
    print("group        df_raw  df_ew  df_loo | lb_raw   lb_loo | mf_raw mf_ew mf_loo")
    for lbl, rows in [("crypto(%d)" % len(crypto), crypto), ("meteo(%d)" % len(meteo), meteo), ("BM", [bm])]:
        print("%-11s  %5.1f  %5.1f  %5.1f | %7.0f %7.0f | %5.2f %5.2f %5.2f" % (
            lbl, med("df_raw", rows), med("df_ew", rows), med("df_loo", rows),
            med("lb_raw", rows), med("lb_loo", rows),
            med("mf_raw", rows), med("mf_ew", rows), med("mf_loo", rows)))
    c = crypto
    print("\nVERDICTS (crypto medians):")
    print("  (1) TAIL  df: %.1f -> %.1f (loo)  [collapse toward Gaussian?]" % (med("df_raw", c), med("df_loo", c)))
    print("  (2) CLUSTER lb: %.0f -> %.0f (loo) [toward white ~<31?]" % (med("lb_raw", c), med("lb_loo", c)))
    print("  (3) MULTIFRACTAL width: %.2f -> %.2f (loo) [toward 0 monofractal?]" % (med("mf_raw", c), med("mf_loo", c)))
    print("  BM control mf_raw=%.2f (should already be ~0)" % bm["mf_raw"])
    import json
    open(os.path.join(BASE, "docs/proofs_experiment_clock.json"), "w").write(json.dumps(res + [bm], indent=1, default=str))


if __name__ == "__main__":
    main()
