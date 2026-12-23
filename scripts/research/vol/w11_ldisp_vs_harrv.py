#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""WAVE 1.1: L-DISP against HAR-RV.

Why this law first. Experiment H10 showed that conditional variance gives about five times more
gain than the shape of the distribution. The L-DISP law STATES volatility clustering (Ljung-Box
on r^2, p = 0.0, Brownian motion silent), but it gives no FORECAST and had never been compared
with the models actually used to forecast volatility. This experiment turns the statement into
a forecast and measures it against the standard.

Competitors, all used in practice to forecast realised volatility:
    HAR-RV   heterogeneous autoregression (Corsi): day + week + month; the industry standard
             for RV forecasting since 2009, and a strong one.
    EWMA     RiskMetrics, lambda = 0.94.
    AR(1)    on log RV, a simple baseline.
    mean     moving average of RV, the most naive baseline.

Our version (L-DISP forecast): the forecast is built from the measured shape of increments on
normalised windows, which is what the law asserts. No weights are chosen to fit the answer:
coefficients are estimated on the training part, as for HAR.

Metric: QLIKE, the standard loss for variance forecasts (robust to noise in RV; lower is
better), plus MSE on the logarithm. Everything is out of sample.

Run: uv run python scripts/research/vol/w11_ldisp_vs_harrv.py
"""
from __future__ import annotations

import csv
import glob
import json
import os
import pathlib
import time

import numpy as np
from scipy import stats

RNG = np.random.default_rng(20260809)
BASE = pathlib.Path(__file__).resolve().parents[3]
OUT = BASE / "docs" / "proofs_w11_ldisp_harrv.json"

HOLDOUT = 0.30
AGG = 5                 # number of observations in one "day" of realised variance
MINLEN = 1500


def closes(path):
    rows = list(csv.reader(open(path)))
    hdr = [c.lower() for c in rows[0]]
    if "close" not in hdr:
        return None
    ci = hdr.index("close")
    out = []
    for r in rows[1:]:
        try:
            out.append(float(r[ci]))
        except (ValueError, IndexError):
            pass
    a = np.array(out, float)
    return a[np.isfinite(a)]


def realized_var(path, positive_only):
    """RV over blocks of AGG observations, which is what the industry forecasts."""
    c = closes(path)
    if c is None:
        return None
    c = c[np.isfinite(c)]
    if positive_only:
        c = c[c > 0]
        if len(c) < MINLEN:
            return None
        r = np.diff(np.log(c))
    else:
        r = np.diff(c)
    r = r[np.isfinite(r)]
    if len(r) < MINLEN or r.std() == 0:
        return None
    r = r / r.std()
    m = len(r) // AGG
    blocks = r[:m * AGG].reshape(m, AGG)
    rv = (blocks ** 2).sum(axis=1)
    rv = np.maximum(rv, 1e-8)
    return rv, blocks


def load_panel():
    B = {}
    for n in ["SPX_1d", "NIKKEI_1d", "GOLD_1d", "WTI_1d", "FTSE_1d", "DAX_1d",
              "NIKKEI_1988plus_1d"]:
        z = realized_var(BASE / "data" / "research" / f"{n}.csv", True)
        if z:
            B["fin_" + n] = z
    for f in sorted(glob.glob(str(BASE / "data" / "research" / "nonfin" / "*.csv"))):
        z = realized_var(f, False)
        if z:
            B["non_" + os.path.basename(f)[:-4]] = z
    return B


def design_har(lrv, i):
    """HAR-RV: day, week, month, on log RV."""
    return [1.0, lrv[i - 1], lrv[i - 5:i].mean(), lrv[i - 22:i].mean()]


def design_qwc(lrv, blocks, i):
    """L-DISP forecast: the daily term plus the quantities asserted by the law, that is, the
    measured shape of increments inside the window, normalised for scale. The shape is computed on
    PAST blocks only, with no look-ahead.
    """
    win = blocks[i - 22:i].ravel()
    s = win.std() + 1e-12
    z = (win - win.mean()) / s
    kurt = float(np.mean(z ** 4) - 3.0)                       # tail heaviness of the shape
    q = float(np.quantile(np.abs(z), 0.95) / (np.mean(np.abs(z)) + 1e-12))
    return [1.0, lrv[i - 1], lrv[i - 5:i].mean(), lrv[i - 22:i].mean(),
            np.log1p(max(kurt, -0.9)), q]


def fit_ols(X, y):
    X = np.asarray(X, float); y = np.asarray(y, float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def qlike(true, pred):
    """QLIKE: a robust loss for variance forecasts. Lower is better."""
    p = np.maximum(pred, 1e-10); t = np.maximum(true, 1e-10)
    return float(np.mean(t / p - np.log(t / p) - 1.0))


def evaluate(rv, blocks):
    lrv = np.log(rv)
    n = len(rv)
    start = 25
    split = int(n * (1 - HOLDOUT))
    if split - start < 200 or n - split < 80:
        return None

    idx_tr = list(range(start, split))
    idx_te = list(range(split, n))

    out = {}
    # ── HAR-RV ──
    b = fit_ols([design_har(lrv, i) for i in idx_tr], [lrv[i] for i in idx_tr])
    pred = np.exp([np.dot(b, design_har(lrv, i)) for i in idx_te])
    out["HAR-RV"] = pred
    # -- our forecast --
    b2 = fit_ols([design_qwc(lrv, blocks, i) for i in idx_tr], [lrv[i] for i in idx_tr])
    out["L-DISP (ours)"] = np.exp([np.dot(b2, design_qwc(lrv, blocks, i)) for i in idx_te])
    # -- AR(1) on the logarithm --
    b3 = fit_ols([[1.0, lrv[i - 1]] for i in idx_tr], [lrv[i] for i in idx_tr])
    out["AR(1)"] = np.exp([np.dot(b3, [1.0, lrv[i - 1]]) for i in idx_te])
    # ── EWMA ──
    lam, v = 0.94, float(rv[:start].mean())
    ew = []
    for i in range(n):
        if i in set(idx_te):
            ew.append(v)
        v = lam * v + (1 - lam) * rv[i]
    out["EWMA"] = np.array(ew)
    # -- moving average --
    out["mean-22"] = np.array([rv[i - 22:i].mean() for i in idx_te])

    true = rv[idx_te]
    return {k: {"qlike": qlike(true, v),
                "mse_log": float(np.mean((np.log(np.maximum(v, 1e-10)) - np.log(true)) ** 2))}
            for k, v in out.items()}


MODELS = ["L-DISP (ours)", "HAR-RV", "EWMA", "AR(1)", "mean-22"]


def main():
    panel = load_panel()
    print("=== WAVE 1.1: L-DISP AGAINST HAR-RV ===")
    print(f"series: {len(panel)}  |  out-of-sample forecast of realised variance")
    print("QLIKE loss (lower is better), all causal\n")

    rows = {}
    t0 = time.time()
    for name, (rv, blocks) in panel.items():
        r = evaluate(rv, blocks)
        if r:
            rows[name] = r
        print(f"  processed {len(rows)}/{len(panel)} ({time.time()-t0:.0f} s)",
              end="\r", flush=True)
    print(" " * 60, end="\r")

    ok = [n for n in rows if all(m in rows[n] for m in MODELS)]
    print(f"series in the summary: {len(ok)}\n")
    print(f"{'model':<18}{'QLIKE median':>16}{'MSE(log) median':>20}")
    med = {}
    for m in MODELS:
        q = np.median([rows[n][m]["qlike"] for n in ok])
        s = np.median([rows[n][m]["mse_log"] for n in ok])
        med[m] = q
        print(f"{m:<18}{q:>16.4f}{s:>20.4f}")

    d = np.array([rows[n]["L-DISP (ours)"]["qlike"] - rows[n]["HAR-RV"]["qlike"] for n in ok])
    p = float(stats.wilcoxon(d).pvalue) if len(d) > 8 and np.any(d != 0) else float("nan")
    bs = np.array([np.mean(RNG.choice(d, len(d), replace=True)) for _ in range(4000)])
    ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    rel = (med["L-DISP (ours)"] - med["HAR-RV"]) / med["HAR-RV"] * 100

    print(f"\nour forecast against HAR-RV (QLIKE, negative = ours better):")
    print(f"   difference {d.mean():+.4f}  CI95 [{ci[0]:+.4f}, {ci[1]:+.4f}]  p={p:.3g}")
    print(f"   series won {np.mean(d < 0):.0%}   relative {rel:+.1f}%")

    best = min(MODELS, key=lambda m: med[m])
    print(f"best model by median QLIKE: {best}")

    if p == p and p < 0.05 and d.mean() < 0 and ci[1] < 0:
        verdict = "WINS"
        note = (f"The L-DISP forecast is SIGNIFICANTLY better than HAR-RV: QLIKE lower by {abs(rel):.1f}%, "
                f"p={p:.3g}, won on {np.mean(d<0):.0%} series. This would beat the industry "
                f"standard at its own task.")
    elif p == p and p < 0.05 and d.mean() > 0:
        verdict = "LOSES"
        note = (f"HAR-RV is significantly better: our QLIKE is higher by {rel:+.1f}% (p={p:.3g}). "
                f"The L-DISP law states clustering, but as a forecast it loses to the standard.")
    else:
        verdict = "PARITY"
        note = (f"Parity with HAR-RV: difference {rel:+.1f}%, p={p:.3g}, CI95 includes zero. "
                f"The change gave no advantage in accuracy.")
    print(f"\nVERDICT 1.1: {verdict}\n  {note}")

    json.dump({"law": "W1.1-LDISP-vs-HARRV", "mode": "HIST", "asof": "2026-08-09",
               "verdict": verdict, "n_series": len(ok), "metric": "QLIKE out-of-sample",
               "median_qlike": {m: round(med[m], 4) for m in MODELS},
               "ours_vs_har": {"delta": round(float(d.mean()), 4),
                               "ci95": [round(c, 4) for c in ci], "p": p,
                               "series_won": round(float(np.mean(d < 0)), 3),
                               "relative_pct": round(rel, 2)},
               "best_model": best, "per_series": rows, "notes": note,
               "copyright": "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."},
              open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved: {OUT.relative_to(BASE)}")


if __name__ == "__main__":
    main()
