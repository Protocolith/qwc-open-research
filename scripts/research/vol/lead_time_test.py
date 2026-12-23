#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""A3: LEAD TIME (candidate law L-LEAD).

So far COINCIDENCE was shown: the detector fires in periods labelled as crises. A warning BEFORE the event is a
different claim and had never been checked strictly.

Hypothesis L-LEAD: a change of the SHAPE of the distribution (at constant variance) happens BEFORE a large move.

Design (no look-ahead):
  * the shape score at time t uses ONLY data up to t;
  * the event is |increment| in the upper tail within [t+1, t+h];
  * event AND score do not overlap in time by construction;
  * the honest baseline is the same test for standard detectors;
  * BM control: on a series without structure there must be NO lead.

A negative result is as valuable as a positive one and is recorded in the same way.

Run: python scripts/research/vol/lead_time_test.py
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
OUT = os.path.join(BASE, "docs", "proofs_lead_time.json")

WR, WB = 60, 180
HORIZONS = [1, 3, 5, 10, 20]      # how many bars ahead
TAIL_Q = 0.95                      # what counts as a 'large move'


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
            B[name] = (r - r.mean()) / r.std()
    for f in glob.glob(os.path.join(BASE, "logs", "grant_evidence_autocollect", "*_ohlcv_*.csv"))[:1]:
        c = closes(f)
        if c is not None and len(c) > 1500:
            r = np.diff(c); r = r[np.isfinite(r)]
            B["weather_TMAX"] = (r - r.mean()) / (r.std() + 1e-9)
    # control: no structure by construction
    B["_BM_control"] = RNG.standard_normal(3000)
    return B


def norm_unit(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def score_shape(x):
    """L-SHIFT on windows scaled to unit variance, the best single
    shape detector according to A1 (benchmark_full_engine).
    """
    s = np.full(len(x), np.nan)
    for i in range(WB, len(x)):
        s[i] = stats.wasserstein_distance(norm_unit(x[i - WR:i]), norm_unit(x[i - WB:i - WR]))
    return s


def score_vol(x):
    """Baseline: ordinary rolling volatility (what everybody uses)."""
    s = np.full(len(x), np.nan)
    for i in range(WB, len(x)):
        s[i] = x[i - WR:i].std()
    return s


def lead_auc(score, r, h, tail_thr):
    """AUC: does the score at t predict a large move in (t, t+h]? The windows do not overlap."""
    n = len(r)
    y = np.zeros(n, bool)
    for i in range(n - h):
        y[i] = np.max(np.abs(r[i + 1:i + 1 + h])) > tail_thr
    m = np.isfinite(score) & np.arange(n) < (n - h)
    m = np.isfinite(score); m[n - h:] = False
    s, yy = score[m], y[m]
    if yy.sum() < 20 or (~yy).sum() < 20:
        return np.nan
    order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[yy].sum() - yy.sum() * (yy.sum() + 1) / 2) / (yy.sum() * (~yy).sum()))


def main():
    B = load_bases()
    print("=== A3: LEAD TIME (candidate L-LEAD) ===")
    print(f"series: {[k for k in B if not k.startswith('_')]} + BM control")
    print(f"question: does a change of SHAPE predict a large move h bars ahead?\n")
    t0 = time.time()

    rows = {}
    for name, r in B.items():
        thr = np.quantile(np.abs(r), TAIL_Q)
        sh, vo = score_shape(r), score_vol(r)
        rows[name] = {
            "shape": {h: lead_auc(sh, r, h, thr) for h in HORIZONS},
            "vol": {h: lead_auc(vo, r, h, thr) for h in HORIZONS},
            "n": len(r),
        }
        print(f"  {name} done ({time.time()-t0:.0f} s)", end="\r", flush=True)
    print(" " * 60, end="\r")

    real = [k for k in rows if not k.startswith("_")]
    hdr = "".join(f"{'h='+str(h):>9}" for h in HORIZONS)
    print(f"\nSHAPE (QWC): AUC for predicting a large move\n{'series':<16}{hdr}")
    for k in real:
        print(f"{k:<16}" + "".join(f"{rows[k]['shape'][h]:>9.3f}" for h in HORIZONS))
    print(f"{'BM control':<16}" + "".join(f"{rows['_BM_control']['shape'][h]:>9.3f}" for h in HORIZONS))

    print(f"\nVOLATILITY (baseline): the same\n{'series':<16}{hdr}")
    for k in real:
        print(f"{k:<16}" + "".join(f"{rows[k]['vol'][h]:>9.3f}" for h in HORIZONS))
    print(f"{'BM control':<16}" + "".join(f"{rows['_BM_control']['vol'][h]:>9.3f}" for h in HORIZONS))

    med_sh = {h: float(np.nanmedian([rows[k]["shape"][h] for k in real])) for h in HORIZONS}
    med_vo = {h: float(np.nanmedian([rows[k]["vol"][h] for k in real])) for h in HORIZONS}
    bm_sh = {h: rows["_BM_control"]["shape"][h] for h in HORIZONS}

    print(f"\n{'median of shape':<16}" + "".join(f"{med_sh[h]:>9.3f}" for h in HORIZONS))
    print(f"{'median of vol.':<16}" + "".join(f"{med_vo[h]:>9.3f}" for h in HORIZONS))

    best_h = max(HORIZONS, key=lambda h: med_sh[h])
    verdict_lines = []
    if med_sh[best_h] < 0.55:
        verdict = "REFUTED"
        verdict_lines.append(f"The shape does NOT lead: best median {med_sh[best_h]:.3f} at h={best_h}")
        verdict_lines.append(": the level of a coin toss. L-LEAD is NOT confirmed as a law.")
    elif med_sh[best_h] <= med_vo[best_h] + 0.02:
        verdict = "NOT-BETTER-THAN-BASELINE"
        verdict_lines.append(f"The shape leads ({med_sh[best_h]:.3f} at h={best_h}), but is NOT BETTER than")
        verdict_lines.append(f"ordinary volatility ({med_vo[best_h]:.3f}). No edge of its own.")
    else:
        verdict = "SUPPORTED"
        gain = (med_sh[best_h] - med_vo[best_h]) / med_vo[best_h] * 100
        verdict_lines.append(f"The shape leads: {med_sh[best_h]:.3f} at h={best_h}, "
                             f"against {med_vo[best_h]:.3f} for volatility ({gain:+.1f}%).")
    if abs(bm_sh[best_h] - 0.5) > 0.05:
        verdict_lines.append(f"WARNING: the BM control gives {bm_sh[best_h]:.3f} instead of ~0.5; "
                             "the procedure may produce false positives.")
    else:
        verdict_lines.append(f"The BM control is clean: {bm_sh[best_h]:.3f} is about 0.5 (no false positives).")

    print(f"\nVERDICT: {verdict}")
    for line in verdict_lines:
        print("  " + line)

    json.dump({"law": "L-LEAD (candidate)", "mode": "HIST", "asof": "2026-08-08",
               "verdict": verdict, "best_horizon": best_h,
               "median_shape_auc": med_sh, "median_vol_auc": med_vo, "bm_control_auc": bm_sh,
               "per_series": {k: {"shape": v["shape"], "vol": v["vol"], "n": v["n"]}
                              for k, v in rows.items()},
               "notes": " ".join(verdict_lines),
               "copyright": "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."},
              open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved: {os.path.relpath(OUT, BASE)}  ({time.time()-t0:.0f} s)")


if __name__ == "__main__":
    main()


# ─────────────────────────────────────────────────────────────────────────────
# A3b: GAIN BEYOND VOLATILITY (started after L-LEAD had been refuted)
#
# Why this question is better. The shape detector is blind to scale BY
# CONSTRUCTION: windows are scaled to unit variance. Losing to volatility in the
# prediction of large moves is therefore a consequence of the design: a large
# move is mainly determined by scale, and scale was removed on purpose.
#
# The real question: does the shape carry information that is NOT in volatility?
# Check: logistic regression on [vol] against [vol + shape], difference of AUC
# out of sample. Without a gain the shape is redundant.
# ─────────────────────────────────────────────────────────────────────────────
def incremental_value():
    B = load_bases()
    print("\n\n=== A3b: DOES THE SHAPE ADD ANYTHING BEYOND VOLATILITY? ===")
    print("out of sample: trained on the first half, tested on the second\n")
    H = 5
    out = {}
    for name, r in B.items():
        thr = np.quantile(np.abs(r), TAIL_Q)
        sh, vo = score_shape(r), score_vol(r)
        n = len(r)
        y = np.zeros(n, bool)
        for i in range(n - H):
            y[i] = np.max(np.abs(r[i + 1:i + 1 + H])) > thr
        m = np.isfinite(sh) & np.isfinite(vo); m[n - H:] = False
        idx = np.where(m)[0]
        if len(idx) < 400:
            continue
        cut = len(idx) // 2
        tr, te = idx[:cut], idx[cut:]

        def auc_of(p, yy):
            if yy.sum() < 10 or (~yy).sum() < 10:
                return np.nan
            o = np.argsort(p); rk = np.empty(len(p)); rk[o] = np.arange(1, len(p) + 1)
            return float((rk[yy].sum() - yy.sum() * (yy.sum() + 1) / 2) / (yy.sum() * (~yy).sum()))

        def fit_predict(cols):
            X = np.column_stack([np.log(vo[tr] + 1e-12) if c == "v" else sh[tr] for c in cols])
            Xt = np.column_stack([np.log(vo[te] + 1e-12) if c == "v" else sh[te] for c in cols])
            mu, sd = X.mean(0), X.std(0) + 1e-12
            X = (X - mu) / sd; Xt = (Xt - mu) / sd
            X = np.column_stack([np.ones(len(X)), X]); Xt = np.column_stack([np.ones(len(Xt)), Xt])
            w = np.zeros(X.shape[1])
            for _ in range(300):                     # plain gradient descent, no libraries
                p = 1 / (1 + np.exp(-X @ w))
                w -= 0.5 * X.T @ (p - y[tr]) / len(X)
            return auc_of(Xt @ w, y[te])

        a_v = fit_predict(["v"]); a_vs = fit_predict(["v", "s"])
        out[name] = {"vol_only": a_v, "vol_plus_shape": a_vs,
                     "gain_pp": (a_vs - a_v) * 100 if np.isfinite(a_v) and np.isfinite(a_vs) else None}
        print(f"  {name:<16} vol. {a_v:.3f}  ->  vol.+shape {a_vs:.3f}   "
              f"gain {(a_vs - a_v) * 100:+.2f} pp")

    real = [k for k in out if not k.startswith("_")]
    gains = [out[k]["gain_pp"] for k in real if out[k]["gain_pp"] is not None]
    med = float(np.median(gains)) if gains else float("nan")
    pos = sum(g > 0 for g in gains)
    bm = out.get("_BM_control", {}).get("gain_pp")
    print(f"\n  median gain over real series: {med:+.2f} pp  "
          f"(positive in {pos} of {len(gains)})")
    if bm is not None:
        print(f"  BM control: {bm:+.2f} pp (should be ~0)")

    if med > 1.0 and pos >= len(gains) * 0.7:
        v = "SUPPORTED"
        note = (f"The shape carries information beyond volatility: median gain {med:+.2f} pp "
                f"of out-of-sample AUC, positive in {pos} of {len(gains)} series.")
    elif med > 0.3:
        v = "WEAK"
        note = (f"There is a gain, but it is small: {med:+.2f} pp. It has no practical value as a separate "
                "product; as an addition to an existing risk process, possibly.")
    else:
        v = "REFUTED"
        note = (f"There is no gain: {med:+.2f} pp. The shape is redundant given volatility "
                "for predicting large moves.")
    print(f"\n  VERDICT A3b: {v}\n  {note}")

    p = os.path.join(BASE, "docs", "proofs_shape_increment.json")
    json.dump({"law": "L-LEAD-increment (candidate)", "mode": "HIST", "asof": "2026-08-08",
               "verdict": v, "horizon": H, "median_gain_pp": med,
               "positive_series": pos, "total_series": len(gains),
               "bm_control_gain_pp": bm, "per_series": out, "notes": note,
               "copyright": "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."},
              open(p, "w"), indent=1, ensure_ascii=False)
    print(f"\n  saved: {os.path.relpath(p, BASE)}")


if __name__ == "__main__":
    incremental_value()
