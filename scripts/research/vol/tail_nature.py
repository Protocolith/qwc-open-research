#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Resolve the ⚠️ 'point-alpha not robust': is the tail POWER-LAW or EXPONENTIALLY-TEMPERED?

If the far tail is pure power law:  log P(|X|>x) ~ -alpha * log(x)   (linear in log x)
If exponentially tempered (NIG-like): log P(|X|>x) ~ -lambda * x     (linear in x)
Whichever fits the far tail better (higher R^2) decides. Tempered => single power-law alpha
does NOT exist (Hill/GPD 'disagreement' is expected), consistent with NIG/GH clock family.
BM control: Gaussian tail is even faster (exponential in x^2) => tempered wins strongly.
"""
from __future__ import annotations
import os, sys, glob
import numpy as np
RNG = np.random.default_rng(20260728)
CDIR = "lost-session-data"


def rets(p):
    c = np.loadtxt(p); c = c[np.isfinite(c) & (c > 0)]; r = np.diff(np.log(c))
    return (r - r.mean()) / r.std()


def tail_fit(z, q=0.95):
    a = np.sort(np.abs(z))
    u = np.quantile(a, q)
    x = a[a > u]
    n = len(x)
    if n < 100:
        return None
    # empirical CCDF on the exceedances
    ranks = np.arange(n, 0, -1) / n            # P(|X|>x) descending
    ly = np.log(ranks)
    # power-law fit: ly ~ b - alpha*log(x)
    A1 = np.polyfit(np.log(x), ly, 1); r2_pow = _r2(np.log(x), ly, A1)
    # tempered/exponential fit: ly ~ b - lam*x
    A2 = np.polyfit(x, ly, 1); r2_exp = _r2(x, ly, A2)
    return {"alpha_pow": -A1[0], "r2_pow": r2_pow, "lam_exp": -A2[0], "r2_exp": r2_exp,
            "winner": "TEMPERED" if r2_exp > r2_pow else "POWER"}


def _r2(x, y, coef):
    yhat = np.polyval(coef, x)
    ss = np.sum((y - yhat) ** 2); st = np.sum((y - y.mean()) ** 2)
    return 1 - ss / st if st > 0 else 0.0


def main():
    files = sorted(glob.glob(os.path.join(CDIR, "*.csv")))
    win = {"TEMPERED": 0, "POWER": 0}
    r2p, r2e = [], []
    print("%-9s  R2_power  R2_tempered  winner" % "asset")
    for f in files:
        z = rets(f)
        if len(z) < 8000:
            continue
        t = tail_fit(z)
        if not t:
            continue
        win[t["winner"]] += 1; r2p.append(t["r2_pow"]); r2e.append(t["r2_exp"])
        if win["TEMPERED"] + win["POWER"] <= 12:
            print("%-9s   %.3f     %.3f      %s" %
                  (os.path.basename(f)[:-4], t["r2_pow"], t["r2_exp"], t["winner"]))
    print("\n=== VERDICT across %d crypto ===" % (win["TEMPERED"] + win["POWER"]))
    print("TEMPERED (semi-heavy, NIG-like) wins: %d | POWER-law wins: %d" % (win["TEMPERED"], win["POWER"]))
    print("median R2: power=%.3f  tempered=%.3f" % (np.median(r2p), np.median(r2e)))
    # BM control
    bm = RNG.normal(0, 1, 60000); t = tail_fit(bm)
    print("BM control: R2_power=%.3f R2_tempered=%.3f winner=%s (Gaussian tail even faster)"
          % (t["r2_pow"], t["r2_exp"], t["winner"]))
    print("\nInterpretation: if TEMPERED wins, a single power-law alpha does NOT exist —")
    print("the Hill/GPD 'disagreement' is EXPECTED (tail is exponentially tempered, NIG/GH).")


if __name__ == "__main__":
    main()
