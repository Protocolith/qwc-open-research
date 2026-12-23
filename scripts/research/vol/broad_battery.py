#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Broad multi-series finalization: 32 crypto (2014 pull) + 2 meteo + BM control.
Cross-sectional honest verdicts with FDR (Benjamini-Hochberg) for L-SKEW/L-TAIL.
Closes: F-family df spread, alpha spread (Hill vs GPD), skew universality, tail asymmetry.
"""
from __future__ import annotations
import os, sys, glob, csv
import numpy as np
from scipy import stats

RNG = np.random.default_rng(20260728)
SCRATCH = os.environ.get("CRYPTO_DIR",
    "lost-session-data")


def rets_from_col(path, col="close"):
    c = np.loadtxt(path)
    c = c[np.isfinite(c) & (c > 0)]
    return np.diff(np.log(c))


def rets_ohlcv(path):
    rows = list(csv.DictReader(open(path)))
    c = np.array([float(r["close"]) for r in rows if r.get("close") not in (None, "", "NaN")])
    c = c[np.isfinite(c) & (c > 0)]
    return np.diff(np.log(c))


def hill(x, frac=0.05):
    x = np.sort(x[x > 0])[::-1]
    k = min(max(30, int(frac * len(x))), len(x) - 1)
    return 1.0 / np.mean(np.log(x[:k] / x[k])) if k >= 30 else np.nan


def gpd_alpha(r, q=0.95):
    a = np.abs(r); u = np.quantile(a, q); exc = a[a > u] - u
    if len(exc) < 60:
        return np.nan
    c, _, _ = stats.genpareto.fit(exc, floc=0.0)
    return (1.0 / c) if c > 1e-3 else np.inf


def fdr(pvals, q=0.05):
    p = np.array(pvals); n = len(p); order = np.argsort(p)
    thresh = q * (np.arange(1, n + 1)) / n
    passed = p[order] <= thresh
    kmax = np.where(passed)[0].max() + 1 if passed.any() else 0
    keep = np.zeros(n, bool)
    if kmax:
        keep[order[:kmax]] = True
    return keep


def analyze(name, r):
    df, _, sc = stats.t.fit((r - r.mean()) / r.std(), floc=0.0)
    sk = stats.skew(r); skp = stats.skewtest(r).pvalue
    aH = hill(r); aG = gpd_alpha(r)
    # tail asym bootstrap (Hill L - Hill R)
    def hd(x):
        return hill(-x[x < 0]) - hill(x[x > 0])
    base = hd(r); B = 800; n = len(r); dd = np.empty(B)
    for b in range(B):
        dd[b] = hd(r[RNG.integers(0, n, n)])
    lo, hi = np.percentile(dd, [2.5, 97.5])
    return {"name": name, "n": len(r), "t_df": float(df), "skew": float(sk), "skew_p": float(skp),
            "alpha_hill": float(aH), "alpha_gpd": float(aG),
            "tail_asym": float(base), "asym_lo": float(lo), "asym_hi": float(hi)}


def main():
    res = []
    base = os.path.join(os.path.dirname(__file__), "..", "..", "..")
    for f in sorted(glob.glob(os.path.join(SCRATCH, "*.csv"))):
        r = rets_from_col(f)
        if len(r) >= 2000:
            res.append(analyze(os.path.basename(f)[:-4], r))
    for lbl, p in [("ASN_meteo", "logs/grant_evidence_autocollect/ASN00066062_ohlcv_2015-01-01_2022-12-31_ncei.csv"),
                   ("USW_meteo", "logs/grant_evidence_autocollect/USW00094728_ohlcv_2015-01-01_2022-12-31_ncei.csv")]:
        fp = os.path.join(base, p)
        if os.path.exists(fp):
            res.append(analyze(lbl, rets_ohlcv(fp)))
    bm = analyze("BM_control", RNG.normal(0, 0.005, 60000))

    crypto = [x for x in res if x["name"] not in ("ASN_meteo", "USW_meteo")]
    dfs = np.array([x["t_df"] for x in crypto])
    aH = np.array([x["alpha_hill"] for x in crypto])
    aG = np.array([x["alpha_gpd"] for x in crypto if np.isfinite(x["alpha_gpd"])])
    sk = np.array([x["skew"] for x in crypto])
    skkeep = fdr([x["skew_p"] for x in crypto])
    asym_sig = np.array([not (x["asym_lo"] <= 0 <= x["asym_hi"]) for x in crypto])

    print("=== BROAD FINALIZATION: %d crypto + 2 meteo + BM ===" % len(crypto))
    print("F-family t_df: median=%.2f range=[%.2f, %.2f]  (BM df=%.0f)" %
          (np.median(dfs), dfs.min(), dfs.max(), bm["t_df"]))
    print("alpha Hill: median=%.2f range=[%.2f,%.2f] | alpha GPD: median=%.2f range=[%.2f,%.2f]" %
          (np.median(aH), aH.min(), aH.max(), np.median(aG), aG.min(), aG.max()))
    print("  -> Hill vs GPD medians differ by %.2f  (estimator disagreement)" % abs(np.median(aH) - np.median(aG)))
    print("L-SKEW: median skew=%.3f | %d/%d negative | %d/%d signif after FDR" %
          (np.median(sk), int((sk < 0).sum()), len(sk), int(skkeep.sum()), len(sk)))
    print("L-TAIL: %d/%d series asymmetric (bootstrap CI excludes 0)" % (int(asym_sig.sum()), len(asym_sig)))
    print("BM control: skew=%.3f skew_sig_p=%.3f alpha_hill=%.2f tail_asym_sig=%s" %
          (bm["skew"], bm["skew_p"], bm["alpha_hill"], not (bm["asym_lo"] <= 0 <= bm["asym_hi"])))
    print()
    print("per-series (name: df, skew(p), aHill, aGPD, asym[lo,hi]):")
    for x in crypto + [r for r in res if r["name"].endswith("meteo")]:
        print("  %-9s df=%4.1f skew=%+.2f(p=%.1e) aH=%4.1f aG=%s asym=%+.2f[%+.2f,%+.2f]" %
              (x["name"], x["t_df"], x["skew"], x["skew_p"], x["alpha_hill"],
               ("%.1f" % x["alpha_gpd"]) if np.isfinite(x["alpha_gpd"]) else " inf",
               x["tail_asym"], x["asym_lo"], x["asym_hi"]))


if __name__ == "__main__":
    main()
