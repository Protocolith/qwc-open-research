#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""A1 final — STATISTICAL leading power (whole panel, not one event).
Does CAUSAL lambda_lower (past-only trailing window) predict FUTURE joint drawdown (next H days)?
Spearman corr + AUC (top-quartile lambda -> top-quartile future stress). BM control = no power.
Honest: no lookahead in lambda; future stress strictly after."""
from __future__ import annotations
import os, glob, csv
import numpy as np
from scipy import stats
RNG = np.random.default_rng(20260729)
# The panel IS STORED with the project (fixed on 2026-08-09): this used to be a path into
# the temporary folder of a session, which vanished with it, and 11 records
# of pillar C became irreproducible.
PANEL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "..", "..", "..", "data", "research", "cpanel")


def load():
    data = {}
    for f in sorted(glob.glob(os.path.join(PANEL, "*.csv"))):
        d = {}
        for row in csv.reader(open(f)):
            if len(row) == 2:
                d[row[0]] = float(row[1])
        data[os.path.basename(f)[:-4]] = d
    common = sorted(set.intersection(*[set(v) for v in data.values()]))
    return np.vstack([np.diff(np.log([data[s][t] for t in common])) for s in data])


def lam_lower(W, q=0.10):
    n = W.shape[0]; v = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = W[i], W[j]
            la = a < np.quantile(a, q); lb = b < np.quantile(b, q)
            if la.sum():
                v.append((la & lb).sum() / la.sum())
    return float(np.median(v)) if v else np.nan


def auc(x, y):
    o = np.argsort(x); r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def evaluate(R, label, win=480, H=240, step=24):
    n, T = R.shape
    lam, fut = [], []
    for e in range(win, T - H, step):
        lam.append(lam_lower(R[:, e - win:e]))                 # past-only
        blk = R[:, e:e + H]                                     # strictly future H bars
        xsec = blk.mean(axis=0)                                  # cross-sectional mean return per future bar
        fut.append(float(-xsec.min()))                          # worst joint down-move ahead (varies)
    lam, fut = np.array(lam), np.array(fut)
    sp = stats.spearmanr(lam, fut).correlation
    hi = (fut > np.quantile(fut, 0.75)).astype(int)             # top-quartile future stress
    a = auc(lam, hi)
    print(f"  {label:16s} Spearman(lambda_lower_past, future_joint_drawdown)={sp:+.3f}  AUC(predict top-25%% stress)={a:.3f}")
    return sp, a


def main():
    print("=== CAUSAL lambda_lower predicts FUTURE joint drawdown? (past-only lambda, future stress) ===")
    R = load()
    sp, a = evaluate(R, "REAL crypto")
    n, T = R.shape
    BM = RNG.normal(0, 0.01, (n, T))
    spb, ab = evaluate(BM, "BM control")
    print(f"\n  verdict: {'LEADING (Spearman>0.2 & AUC>0.6) — early-warning has statistical power' if sp>0.2 and a>0.6 else 'weak/none'}"
          f" | BM ~ chance (Spearman {spb:+.2f}, AUC {ab:.2f})")
    import json
    json.dump({"spearman": sp, "auc": a, "bm_spearman": spb, "bm_auc": ab},
              open("docs/proofs_C_predictive.json", "w"), indent=1)


if __name__ == "__main__":
    main()
