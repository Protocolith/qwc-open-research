#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""A1: FULL ENGINE INSTEAD OF A PROXY (closes a caveat of the benchmark of 2026-07-31).

In that run QWC was represented by a CRUDE PROXY (kurtosis + quantile ratio) and reached an AUC of 0.64 on silent tail
thickening at constant variance. The report said that 0.64 was a lower bound and that nothing more would be claimed WITHOUT
A MEASUREMENT. This script measures.

Instead of the proxy we take the FUNCTIONALS OF THE LAWS themselves, each with its own record in docs/proofs/hist:
    L-EVT          tail index (Hill estimator)               -> L-EVT.json
    dark-fraction  tail mass invisible to a Gaussian         -> dark-fraction.json
    L-SHIFT        Wasserstein distance between windows      -> L-SHIFT.json
All three are computed on windows SCALED TO UNIT VARIANCE, so by construction they react only to a change of SHAPE.

Honesty of the design:
  * NO TUNED WEIGHTS. The combination is the mean of standardised |differences|, standardised within the run. The
    variant det_qwc_shift, ONE law without any combination, is reported separately.
  * The same detector and configuration are used for ALL domains and ALL three types of planted change.
  * The proxy of 2026-07-31 stays in the table as a baseline.

Run:    python scripts/research/vol/benchmark_full_engine.py
Output: docs/proofs_benchmark_full_engine.json and a printed table.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import time

import numpy as np
from scipy import stats

RNG = np.random.default_rng(20260808)
BASE = os.path.join(os.path.dirname(__file__), "..", "..", "..")
DDIR = os.path.join(BASE, "data", "research")
OUT = os.path.join(BASE, "docs", "proofs_benchmark_full_engine.json")

WR, WB, WARM = 60, 180, 180          # recent window, background window and warm-up as in the run of 07-31
TRIALS = 12


# ------------------------------ data ------------------------------
def closes(path, col="close"):
    rows = list(csv.reader(open(path)))
    hdr = [c.lower() for c in rows[0]]
    if col not in hdr:
        return None
    ci = hdr.index(col)
    out = []
    for r in rows[1:]:
        try:
            out.append(float(r[ci]))
        except (ValueError, IndexError):
            pass
    a = np.array(out, float)
    return a[np.isfinite(a) & (a > 0)]


def load_bases():
    B = {}
    for name in ["SPX_1d", "NIKKEI_1d", "GOLD_1d", "WTI_1d", "FTSE_1d"]:
        c = closes(os.path.join(DDIR, name + ".csv"))
        if c is not None and len(c) > 3000:
            r = np.diff(np.log(c))
            B[name] = ((r - r.mean()) / r.std())[-1800:]
    for f in glob.glob(os.path.join(BASE, "logs", "grant_evidence_autocollect", "*_ohlcv_*.csv"))[:1]:
        c = closes(f)
        if c is not None and len(c) > 1500:
            r = np.diff(c)
            r = r[np.isfinite(r)]
            B["weather_TMAX"] = ((r - r.mean()) / (r.std() + 1e-9))[-1800:]
    return B


# ---------------------- functionals of the laws ----------------------
def hill_alpha(x, frac=0.10):
    """L-EVT: power-law tail index (Hill estimator). Record: L-EVT.json"""
    a = np.sort(np.abs(x))[::-1]
    k = min(max(15, int(frac * len(a))), len(a) - 1)
    tail = a[:k]
    denom = np.mean(np.log(tail / a[k])) if a[k] > 0 else np.nan
    return 1.0 / denom if denom and np.isfinite(denom) and denom > 1e-9 else np.nan


def dark_fraction(x, q=0.01):
    """dark-fraction: how many times the real mass beyond the Gaussian threshold exceeds the expected one.
    Record: dark-fraction.json
    """
    thr = stats.norm.ppf(1.0 - q / 2.0)          # threshold that a Gaussian takes as the q limit
    return float(np.mean(np.abs(x) > thr)) / q   # 1.0 = as for a Gaussian, >1 = heavier


def norm_unit(x):
    """Scaling to unit variance: after it the detector cannot react to a change of
    scale, only to a change of shape.
    """
    s = x.std()
    return (x - x.mean()) / (s + 1e-12)


# ------------------------------ detectors ------------------------------
def det_zscore(x):
    s = np.zeros(len(x))
    s[WARM:] = np.abs(x[WARM:])
    return s


def det_varratio(x):
    s = np.zeros(len(x))
    for i in range(WB, len(x)):
        vr = np.var(x[i - WR:i]); vb = np.var(x[i - WB:i - WR])
        s[i] = abs(np.log((vr + 1e-9) / (vb + 1e-9)))
    return s


def det_proxy_0731(x):
    """Proxy of the run of 2026-07-31, kept as a baseline to show the gain."""
    s = np.zeros(len(x))
    for i in range(WB, len(x)):
        a = norm_unit(x[i - WR:i]); b = norm_unit(x[i - WB:i - WR])
        ka = float(np.mean(a ** 4) - 3.0); kb = float(np.mean(b ** 4) - 3.0)
        qa = np.quantile(np.abs(a), 0.99) / (np.quantile(np.abs(a), 0.5) + 1e-9)
        qb = np.quantile(np.abs(b), 0.99) / (np.quantile(np.abs(b), 0.5) + 1e-9)
        s[i] = abs(ka - kb) + 2.0 * abs(qa - qb)
    return s


def det_qwc_shift(x):
    """ONE law, no combination: L-SHIFT (Wasserstein) on scaled windows.
    Shows that the result is not an artefact of combining several quantities.
    """
    s = np.zeros(len(x))
    for i in range(WB, len(x)):
        a = norm_unit(x[i - WR:i]); b = norm_unit(x[i - WB:i - WR])
        s[i] = stats.wasserstein_distance(a, b)
    return s


def det_qwc_full(x):
    """FULL ENGINE: three functionals on scaled windows, equal weights
    after standardisation. No tuned parameters.
    """
    n = len(x)
    raw = np.full((n, 3), np.nan)
    for i in range(WB, n):
        a = norm_unit(x[i - WR:i]); b = norm_unit(x[i - WB:i - WR])
        ha, hb = hill_alpha(a), hill_alpha(b)
        raw[i, 0] = abs(ha - hb) if np.isfinite(ha) and np.isfinite(hb) else 0.0
        raw[i, 1] = abs(dark_fraction(a) - dark_fraction(b))
        raw[i, 2] = stats.wasserstein_distance(a, b)
    s = np.zeros(n)
    for j in range(3):                              # standardised within the run, not to the answer
        col = raw[WB:, j]
        good = np.isfinite(col)
        if good.sum() < 10:
            continue
        mu, sd = col[good].mean(), col[good].std()
        z = np.zeros(n - WB)
        z[good] = (col[good] - mu) / (sd + 1e-12)
        s[WB:] += z / 3.0
    return s


DETECTORS = {
    "z-score (Gaussian)": det_zscore,
    "variance-change (classic)": det_varratio,
    "QWC proxy (2026-07-31)": det_proxy_0731,
    "QWC L-SHIFT only": det_qwc_shift,
    "QWC FULL ENGINE": det_qwc_full,
}


# ------------------------------ experiment ------------------------------
def inject(base, kind, loc, seg=120):
    x = base.copy(); n = len(x); lab = np.zeros(n)
    j0, j1 = loc, min(loc + seg, n)
    if kind == "variance":
        x[j0:j1] = x[j0:j1] * 3.0
    elif kind == "tail_const_var":
        m = j1 - j0
        t = RNG.standard_t(2.2, m)
        t = t / t.std() * x[j0:j1].std()          # the variance matches EXACTLY
        x[j0:j1] = t
    elif kind == "mean":
        x[j0:j1] = x[j0:j1] + 3.0
    lab[j0:j1] = 1.0
    return x, lab


def auc(score, label):
    m = np.zeros(len(score), bool); m[WARM:] = True
    s, y = score[m], label[m].astype(bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def main():
    B = load_bases()
    kinds = ["variance", "mean", "tail_const_var"]
    res = {k: {d: [] for d in DETECTORS} for k in kinds}
    print(f"=== A1: FULL ENGINE AGAINST THE PROXY ===\ndomains: {list(B)}  |  repeats: {TRIALS}")
    print("one configuration for all domains and all types of change\n")
    t0 = time.time()
    for tr in range(TRIALS):
        for name, base in B.items():
            if len(base) < 700:
                continue
            loc = int(RNG.integers(300, len(base) - 200))
            for kind in kinds:
                x, lab = inject(base, kind, loc)
                for dname, fn in DETECTORS.items():
                    a = auc(fn(x), lab)
                    if np.isfinite(a):
                        res[kind][dname].append(a)
        print(f"  repeat {tr+1}/{TRIALS}  ({time.time()-t0:.0f} s)", end="\r", flush=True)
    print(" " * 60, end="\r")

    out = {k: {d: float(np.mean(v)) for d, v in dd.items() if v} for k, dd in res.items()}
    names = list(DETECTORS)
    w = max(len(n) for n in names) + 2
    print(f"\n{'':<26}" + "".join(f"{n:>{w}}" for n in names))
    titles = {"variance": "variance jump", "mean": "mean shift",
              "tail_const_var": "SILENT TAIL @ const var"}
    for k in kinds:
        print(f"{titles[k]:<26}" + "".join(f"{out[k][n]:>{w}.3f}" for n in names))

    key = "tail_const_var"
    proxy, full = out[key]["QWC proxy (2026-07-31)"], out[key]["QWC FULL ENGINE"]
    best_std = max(out[key]["z-score (Gaussian)"], out[key]["variance-change (classic)"])
    print(f"\n'silent tail' niche: proxy {proxy:.3f} -> full engine {full:.3f} "
          f"({(full-proxy)/proxy*100:+.1f}%)")
    print(f"best standard method here: {best_std:.3f}; "
          f"full engine is better by {(full-best_std)/best_std*100:+.1f}%")
    out["_meta"] = {"trials": TRIALS, "domains": list(B), "wr": WR, "wb": WB,
                    "seconds": round(time.time() - t0, 1),
                    "note": "full engine = proven law functionals (L-EVT/dark-fraction/L-SHIFT) "
                            "on variance-normalised windows; equal weights after standardisation; "
                            "no tuned parameters"}
    json.dump(out, open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved: {os.path.relpath(OUT, BASE)}")


if __name__ == "__main__":
    main()
