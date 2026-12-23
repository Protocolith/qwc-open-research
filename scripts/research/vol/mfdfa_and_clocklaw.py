#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Robust multifractal (MFDFA) + clock-law p(v) fit.

(1) MFDFA replaces the unreliable negative-q structure-function width. Detrended, stable.
    Multifractal width Dh = h(qmin)-h(qmax). BM (monofractal) -> ~0. Test raw vs business-time:
    if Dh collapses in business time -> multifractality is clock-driven (MMAR), now ROBUSTLY.
(2) Clock law: local variance v_t; if r=sqrt(v)*z, z~N, and r~Student-t(df) then v~inverse-gamma
    with shape a=df/2. Fit inverse-gamma to v, compare implied df=2a to measured df. KS test.
BM control throughout.
"""
from __future__ import annotations
import os, sys, glob, csv
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src", "python"))
RNG = np.random.default_rng(20260728)
CDIR = "lost-session-data"
BASE = os.path.join(os.path.dirname(__file__), "..", "..", "..")


def rets_col(p):
    c = np.loadtxt(p); c = c[np.isfinite(c) & (c > 0)]; return np.diff(np.log(c))


def rets_ohlcv(p):
    rows = list(csv.DictReader(open(p)))
    c = np.array([float(r["close"]) for r in rows if r.get("close") not in (None, "", "NaN")])
    c = c[np.isfinite(c) & (c > 0)]; return np.diff(np.log(c))


def loo_sigma(r, w=25):
    a2 = r ** 2; n = len(r); s = np.empty(n); cs = np.concatenate([[0], np.cumsum(a2)])
    for i in range(n):
        lo, hi = max(0, i - w), min(n, i + w + 1)
        s[i] = np.sqrt(max((cs[hi] - cs[lo] - a2[i]) / max(hi - lo - 1, 1), 1e-20))
    return s


def mfdfa_width(x, qs=np.arange(-4, 4.5, 1.0), order=1):
    """Robust multifractal width via MFDFA. Returns h(qmin)-h(qmax)."""
    N = len(x); Y = np.cumsum(x - x.mean())
    scales = np.unique(np.floor(np.logspace(np.log10(16), np.log10(N // 6), 12)).astype(int))
    Fq = np.zeros((len(qs), len(scales)))
    for si, s in enumerate(scales):
        ns = N // s
        segs = []
        for v in range(ns):
            for seg in (Y[v * s:(v + 1) * s], Y[N - (v + 1) * s:N - v * s]):
                t = np.arange(s); c = np.polyfit(t, seg, order)
                segs.append(np.mean((seg - np.polyval(c, t)) ** 2))
        F2 = np.array(segs)
        for qi, q in enumerate(qs):
            if abs(q) < 1e-6:
                Fq[qi, si] = np.exp(0.5 * np.mean(np.log(F2 + 1e-30)))
            else:
                Fq[qi, si] = (np.mean(F2 ** (q / 2))) ** (1.0 / q)
    hq = np.array([np.polyfit(np.log(scales), np.log(Fq[qi] + 1e-30), 1)[0] for qi in range(len(qs))])
    return float(hq.max() - hq.min())


def clock_law_fit(r, w=25):
    v = loo_sigma(r, w) ** 2
    v = v[np.isfinite(v) & (v > 0)]
    a, loc, scale = stats.invgamma.fit(v, floc=0.0)
    df_meas = float(stats.t.fit((r - r.mean()) / r.std(), floc=0.0)[0])
    ks = stats.kstest(v, lambda x: stats.invgamma.cdf(x, a, loc, scale)).pvalue
    return {"invgamma_shape_a": round(float(a), 2), "implied_df_2a": round(2 * float(a), 2),
            "measured_df": round(df_meas, 2), "ks_p_invgamma": round(float(ks), 4)}


def main():
    files = sorted(glob.glob(os.path.join(CDIR, "*.csv")))
    picks = [f for f in files if os.path.basename(f)[:-4] in
             ("BTCUSDT", "ETHUSDT", "ADAUSDT", "SOLUSDT", "DOGEUSDT", "BNBUSDT")]
    print("=== (1) MFDFA multifractal width: raw vs business-time (robust) ===")
    print("%-9s  Dh_raw  Dh_bizT" % "asset")
    dr_r, dr_b = [], []
    for f in picks:
        r = rets_col(f)
        rb = r / loo_sigma(r); rb = rb[np.isfinite(rb)]
        a, b = mfdfa_width(r), mfdfa_width(rb)
        dr_r.append(a); dr_b.append(b)
        print("%-9s   %5.2f   %5.2f" % (os.path.basename(f)[:-4], a, b))
    # meteo + BM
    for lbl, p in [("ASN_meteo", "logs/grant_evidence_autocollect/ASN00066062_ohlcv_2015-01-01_2022-12-31_ncei.csv")]:
        fp = os.path.join(BASE, p)
        if os.path.exists(fp):
            r = rets_ohlcv(fp); rb = r / loo_sigma(r); rb = rb[np.isfinite(rb)]
            print("%-9s   %5.2f   %5.2f" % (lbl, mfdfa_width(r), mfdfa_width(rb)))
    bm = RNG.normal(0, 0.005, 40000)
    print("%-9s   %5.2f   %5.2f  (monofractal ~0 expected)" % ("BM_ctrl", mfdfa_width(bm), mfdfa_width(bm / loo_sigma(bm))))
    print("MEDIAN crypto: Dh_raw=%.2f -> Dh_bizT=%.2f  => %s" %
          (np.median(dr_r), np.median(dr_b),
           "multifractality IS clock-driven (collapses)" if np.median(dr_b) < 0.6 * np.median(dr_r)
           else "partial/inconclusive"))

    print("\n=== (2) Clock law p(v): inverse-gamma fit (v~invgamma => r~Student-t, df=2a) ===")
    print("%-9s  a     implied_df(2a)  measured_df  KS_p" % "asset")
    for f in picks:
        c = clock_law_fit(rets_col(f))
        print("%-9s  %-4s  %-13s  %-11s  %s" % (os.path.basename(f)[:-4],
              c["invgamma_shape_a"], c["implied_df_2a"], c["measured_df"], c["ks_p_invgamma"]))


if __name__ == "__main__":
    main()
