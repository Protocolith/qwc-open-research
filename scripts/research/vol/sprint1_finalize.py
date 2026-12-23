#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Sprint-1 FINALIZATION — rigorous closure of the practical numerical F-laws.

Upgrades the moment-based first pass to proper inference (scipy):
  F-family : MLE Student-t fit + KS goodness-of-fit + AIC vs Normal   -> which family?
  L-EVT    : GPD peaks-over-threshold, shape xi -> alpha=1/xi, threshold stability
  L-ARB    : Monte-Carlo pricer under the MEASURED F (empirical, martingale-adjusted),
             checks put-call parity, convexity (no butterfly<0), monotonicity
  L-SKEW   : D'Agostino skewtest (rigorous p-value)
  L-TAIL   : bootstrap CI on (alpha_left - alpha_right) and asym ratio
Every test also on a synthetic Gaussian random walk (BM control). No free params
beyond estimator windows. Reproducible (seed fixed).
"""
from __future__ import annotations
import os, sys, csv, json
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src", "python"))
RNG = np.random.default_rng(20260728)


def log_returns(path: str, col: str = "close") -> np.ndarray:
    rows = list(csv.DictReader(open(path)))
    c = np.array([float(r[col]) for r in rows if r.get(col) not in (None, "", "NaN")])
    c = c[np.isfinite(c) & (c > 0)]
    return np.diff(np.log(c))


def f_family(r: np.ndarray) -> dict:
    z = (r - r.mean()) / r.std()
    df, loc, scale = stats.t.fit(z, floc=0.0)
    ks_t = stats.kstest(z, lambda x: stats.t.cdf(x, df, loc, scale)).pvalue
    ks_n = stats.kstest(z, lambda x: stats.norm.cdf(x, 0, 1)).pvalue
    ll_t = np.sum(stats.t.logpdf(z, df, loc, scale))
    ll_n = np.sum(stats.norm.logpdf(z, 0, 1))
    aic_t = 2 * 3 - 2 * ll_t
    aic_n = 2 * 2 - 2 * ll_n
    return {"t_df": round(float(df), 2), "ks_p_t": round(float(ks_t), 4),
            "ks_p_norm": round(float(ks_n), 6), "AIC_t": round(float(aic_t), 1),
            "AIC_norm": round(float(aic_n), 1), "t_better": bool(aic_t < aic_n),
            "verdict": ("Student-t (finite df, fat)" if df < 30 and aic_t < aic_n else "near-Gaussian")}


def gpd_alpha(r: np.ndarray) -> dict:
    """POT on |r|; shape xi across thresholds -> alpha=1/xi. Stable = honest point estimate."""
    a = np.abs(r)
    out = {}
    for q in (0.90, 0.95, 0.975, 0.99):
        u = np.quantile(a, q)
        exc = a[a > u] - u
        if len(exc) < 60:
            out[q] = None; continue
        c, loc, scale = stats.genpareto.fit(exc, floc=0.0)   # c = xi
        alpha = (1.0 / c) if c > 1e-6 else float("inf")
        out[q] = {"xi": round(float(c), 3), "alpha": (round(float(alpha), 2) if np.isfinite(alpha) else None),
                  "n_exc": int(len(exc))}
    xis = [v["xi"] for v in out.values() if v]
    return {"by_threshold": out, "xi_range": [round(min(xis), 3), round(max(xis), 3)] if xis else None,
            "stable": bool(xis and (max(xis) - min(xis) < 0.15))}


def arb_free_pricer(r: np.ndarray, n_mc: int = 200_000) -> dict:
    """Price calls/puts under the MEASURED return law (martingale-adjusted), check no-arb.
    Single-step horizon; spot=100; no rates (disc=1)."""
    S0 = 100.0
    samp = r[RNG.integers(0, len(r), n_mc)]
    g = np.exp(samp)
    g *= 1.0 / g.mean()                    # martingale: E[S_T]=S0 exactly
    ST = S0 * g
    strikes = np.linspace(80, 120, 41)
    C = np.array([np.maximum(ST - K, 0).mean() for K in strikes])
    P = np.array([np.maximum(K - ST, 0).mean() for K in strikes])
    parity_err = float(np.max(np.abs((C - P) - (S0 - strikes))))
    butterfly = C[:-2] - 2 * C[1:-1] + C[2:]          # >=0 if convex
    min_bfly = float(butterfly.min())
    dC = np.diff(C); dP = np.diff(P)
    mono_ok = bool((dC <= 1e-6).all() and (dP >= -1e-6).all())
    # scale violations by option-value scale for interpretability
    return {"parity_max_err": round(parity_err, 4),
            "min_butterfly": round(min_bfly, 5),
            "convex_ok": bool(min_bfly >= -1e-3),
            "monotonic_ok": mono_ok,
            "arb_free": bool(parity_err < 1e-2 and min_bfly >= -1e-3 and mono_ok)}


def skew_test(r: np.ndarray) -> dict:
    st = stats.skewtest(r)
    return {"skew": round(float(stats.skew(r)), 4), "z": round(float(st.statistic), 2),
            "p": round(float(st.pvalue), 5), "sig": bool(st.pvalue < 0.05)}


def tail_asym_boot(r: np.ndarray, frac=0.05, B=1500) -> dict:
    def hill(x):
        x = np.sort(x[x > 0])[::-1]
        k = max(30, int(frac * len(x)))
        k = min(k, len(x) - 1)
        if k < 30:
            return np.nan
        return 1.0 / np.mean(np.log(x[:k] / x[k]))
    base = hill(-r[r < 0]) - hill(r[r > 0])
    diffs = np.empty(B)
    n = len(r)
    for b in range(B):
        s = r[RNG.integers(0, n, n)]
        diffs[b] = hill(-s[s < 0]) - hill(s[s > 0])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"alphaL_minus_alphaR": round(float(base), 3),
            "ci95": [round(float(lo), 3), round(float(hi), 3)],
            "asymmetric": bool(not (lo <= 0 <= hi))}


def run(name, r):
    return {"name": name, "n": int(len(r)),
            "F_family": f_family(r), "L_EVT_gpd": gpd_alpha(r),
            "L_ARB": arb_free_pricer(r), "L_SKEW": skew_test(r),
            "L_TAIL": tail_asym_boot(r)}


def main():
    base = os.path.join(os.path.dirname(__file__), "..", "..", "..")
    ds = [("BTCUSDT_1h", "specs/calibration/BTCUSDT_1h_calib.csv"),
          ("ASN_temp_meteo", "logs/grant_evidence_autocollect/ASN00066062_ohlcv_2015-01-01_2022-12-31_ncei.csv"),
          ("USW_TMAX_meteo", "logs/grant_evidence_autocollect/USW00094728_ohlcv_2015-01-01_2022-12-31_ncei.csv")]
    res = []
    for label, p in ds:
        fp = os.path.join(base, p)
        if not os.path.exists(fp):
            print("SKIP", label); continue
        r = log_returns(fp)
        if len(r) < 800:
            print("SKIP short", label, len(r)); continue
        res.append(run(label, r))
    res.append(run("BM_control", RNG.normal(0, 0.005, 19999)))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
