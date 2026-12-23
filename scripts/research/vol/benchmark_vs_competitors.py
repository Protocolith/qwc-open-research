#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""DECISIVE TEST: is there a STRONG, UNIQUE advantage vs COMPETITORS (not vs random)?

Hypothesis: standard monitoring (Gaussian z-score, variance-change) detects MEAN/VARIANCE shifts but is
BLIND to a TAIL-SHAPE shift at CONSTANT variance — i.e. 'silent risk buildup' (regime gets fatter-tailed
without any volatility change). QWC measures F (shape beyond variance) → should catch what they miss.

Ground-truth benchmark on REAL base series (finance + weather + physiology), ONE config for all
(universality), AUC of each detector vs injected changes of 3 types. If QWC wins DECISIVELY on the
constant-variance tail shift while baselines fail → strong, unique, demand-relevant product. Else: honest.
"""
from __future__ import annotations
import os, csv, glob
import numpy as np
from scipy import stats
RNG = np.random.default_rng(20260731)
BASE = os.path.join(os.path.dirname(__file__), "..", "..", "..")
DDIR = os.path.join(BASE, "data", "research")


def closes(path, col="close"):
    rows = list(csv.reader(open(path))); hdr = [c.lower() for c in rows[0]]
    if col not in hdr:
        return None
    ci = hdr.index(col); out = []
    for r in rows[1:]:
        try:
            out.append(float(r[ci]))
        except (ValueError, IndexError):
            pass
    a = np.array(out, float); a = a[np.isfinite(a) & (a > 0)]
    return a


def load_bases():
    B = {}
    for name in ["SPX_1d", "NIKKEI_1d", "GOLD_1d", "WTI_1d", "FTSE_1d"]:
        c = closes(os.path.join(DDIR, name + ".csv"))
        if c is not None and len(c) > 3000:
            r = np.diff(np.log(c)); r = (r - r.mean()) / r.std(); B[name] = r[-1800:]
    # weather (real, non-finance) from grant evidence
    for f in glob.glob(os.path.join(BASE, "logs", "grant_evidence_autocollect", "*_ohlcv_*.csv"))[:1]:
        c = closes(f)
        if c is not None and len(c) > 1500:
            r = np.diff(c); r = r[np.isfinite(r)]; r = (r - r.mean()) / (r.std() + 1e-9); B["weather_TMAX"] = r[-1800:]
    return B


def _kurt(z):                                    # fast excess kurtosis (avoid scipy overhead)
    return float(np.mean(z ** 4) - 3.0)


# ---------- detectors: each returns a per-position score (higher = more anomalous/changed) ----------
def det_zscore(x, w=60):
    s = np.zeros(len(x))
    for i in range(w, len(x)):
        s[i] = abs(x[i])                          # Gaussian outlier score (std=1 by construction)
    return s


def det_varratio(x, wr=30, wb=120):
    s = np.zeros(len(x))
    for i in range(wb, len(x)):
        vr = np.var(x[i - wr:i]); vb = np.var(x[i - wb:i - wr])
        s[i] = abs(np.log((vr + 1e-9) / (vb + 1e-9)))   # variance-change detector (classic)
    return s


def det_qwc_shape(x, wr=60, wb=180):
    """Shape/tail change at MATCHED scale: normalize both windows to unit variance, compare tail-heaviness.
    Catches fatter tails even when variance is unchanged (what Gaussian/variance monitors miss)."""
    s = np.zeros(len(x))
    for i in range(wb, len(x)):
        a = x[i - wr:i]; b = x[i - wb:i - wr]
        a = (a - a.mean()) / (a.std() + 1e-9); b = (b - b.mean()) / (b.std() + 1e-9)
        # tail-heaviness proxy at unit variance: excess kurtosis + 99/50 quantile ratio
        ka = _kurt(a); kb = _kurt(b)
        qa = np.quantile(np.abs(a), 0.99) / (np.quantile(np.abs(a), 0.5) + 1e-9)
        qb = np.quantile(np.abs(b), 0.99) / (np.quantile(np.abs(b), 0.5) + 1e-9)
        s[i] = abs(ka - kb) + 2.0 * abs(qa - qb)
    return s


DETECTORS = {"z-score (Gaussian)": det_zscore, "variance-change (classic)": det_varratio,
             "QWC shape/tail": det_qwc_shape}


def inject(base, kind, loc, seg=120):
    """Return a modified copy with a change of `kind` starting at loc, and a label mask near loc."""
    x = base.copy(); n = len(x); lab = np.zeros(n)
    j0, j1 = loc, min(loc + seg, n)
    if kind == "variance":                        # 3x volatility (baselines SHOULD catch)
        x[j0:j1] = x[j0:j1] * 3.0
    elif kind == "tail_const_var":                # fatter tail, SAME variance (the silent-risk case)
        m = j1 - j0
        t = RNG.standard_t(2.2, m); t = t / t.std() * x[j0:j1].std()   # match variance exactly
        x[j0:j1] = t
    elif kind == "mean":                          # level shift
        x[j0:j1] = x[j0:j1] + 3.0
    lab[j0:j1] = 1.0
    return x, lab


def auc(score, label, warm=180):
    m = np.zeros(len(score), bool); m[warm:] = True
    s, y = score[m], label[m].astype(bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def main():
    B = load_bases()
    print(f"=== DECISIVE BENCHMARK vs COMPETITORS — bases: {list(B)} ===")
    print("(one detector config for ALL series & domains = universality; AUC vs injected ground truth)\n")
    kinds = ["variance", "mean", "tail_const_var"]
    res = {k: {d: [] for d in DETECTORS} for k in kinds}
    TR = 24
    for _ in range(TR):
        for name, base in B.items():
            if len(base) < 700:
                continue
            loc = int(RNG.integers(300, len(base) - 200))
            for kind in kinds:
                x, lab = inject(base, kind, loc)
                for dname, fn in DETECTORS.items():
                    res[kind][dname].append(auc(fn(x), lab))
    print("%-22s | %-10s %-10s %-14s" % ("injected change →", "variance", "mean", "tail@const-var"))
    print("-" * 64)
    for dname in DETECTORS:
        row = [np.nanmean(res[k][dname]) for k in kinds]
        print("%-22s | %-10.2f %-10.2f %-14.2f" % (dname, row[0], row[1], row[2]))
    print("\n(0.5 = blind/coin, 1.0 = perfect detection)")
    tcv = {d: np.nanmean(res["tail_const_var"][d]) for d in DETECTORS}
    q = tcv["QWC shape/tail"]; best_base = max(v for d, v in tcv.items() if d != "QWC shape/tail")
    print("\nVERDICT (honest):")
    if q > 0.65 and q - best_base > 0.12:
        print(f"  STRONG UNIQUE EDGE: on a tail-shift at CONSTANT variance QWC scores AUC {q:.2f} while the best")
        print(f"  standard monitor scores {best_base:.2f} (near-blind). This is 'silent risk buildup' detection —")
        print(f"  real demand (pre-crash regimes, PdM, systemic), universal, and objective (no sales needed).")
    else:
        print(f"  NO decisive edge on tail@const-var (QWC {q:.2f} vs best baseline {best_base:.2f}). Honest — need")
        print(f"  a different differentiator; do NOT go to market on this.")
    import json
    json.dump({k: {d: float(np.nanmean(res[k][d])) for d in DETECTORS} for k in kinds},
              open("docs/proofs_benchmark_vs_competitors.json", "w"), indent=1)


if __name__ == "__main__":
    main()
