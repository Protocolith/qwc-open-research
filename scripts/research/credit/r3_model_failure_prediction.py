#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""R3: PREDICTING THE FAILURE OF A RISK MODEL. The goal changes from computing risk to watching the model.

WHY THIS. R1 confirmed that there is no advantage over conditional EVT. Supervision of models (model risk management, SR 11-7 in the US,
TRIM at the ECB) is a separate task: a bank must check continuously whether its risk model is still valid. The usual tools are the PSI
(population stability index) and the Kolmogorov-Smirnov test. Both react to a shift of the WHOLE distribution, where scale dominates. But
a risk model already contains GARCH, which removes scale; it fails when the SHAPE changes at constant variance.

THE TASK AS A DECISION. The deployed model is conditional EVT (McNeil-Frey), the winner of R1. Question for each day t, strictly from the
past:

    WILL THIS MODEL FAIL WITHIN THE NEXT 250 DAYS?

Failure is defined by the supervisor: 5 or more breaches of the 99% VaR in 250 days, that is, leaving the green zone of the Basel traffic
light (2.5 are expected).

COMPETITORS
  PSI               standard of model monitoring;
  KS                two-sample Kolmogorov-Smirnov;
  BOCPD, CUSUM      standards of change detection;
  volatility ratio  a naive but strong feature;
  RECENT BREACHES   the most dangerous competitor: a model that was breached last week will probably be breached again. Without this
                    control the result is worth nothing.

THE MAIN QUESTION is not 'are we better' but 'DO WE ADD ANYTHING'. The decisive measure is the GAIN IN AUC of a logistic regression when our
feature is added to 'PSI + recent breaches', trained and tested on DIFFERENT series (cross-validation over series, not over time).

Run: python scripts/research/credit/r3_model_failure_prediction.py
"""
from __future__ import annotations

import json
import math
import pathlib
import sys
import time

import numpy as np
from scipy import stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from r1_credit_var_es_vs_world import (  # noqa: E402
    evt_qe, garch_path, load_panel)

BASE = pathlib.Path(__file__).resolve().parents[3]
OUT = BASE / "docs" / "proofs_r3_model_failure.json"

WARM = 750
POOL = 750
HORIZON = 250        # prediction horizon = supervisory window
FAIL_BREACHES = 5    # leaving the Basel green zone with 250 days and 99%
ALPHA = 0.99
WR, WB = 60, 180     # windows of our detector, the same as in all waves
REF_W, CUR_W = 500, 250   # windows for PSI/KS: reference and current


# ======================== monitoring features ========================
def psi(ref, cur, bins=10):
    """Population stability index, the industry standard of model monitoring.
    Industry thresholds: <0.10 stable, 0.10-0.25 shift, >0.25 alarm.
    """
    edges = np.quantile(ref, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(ref, edges)[0] / len(ref)
    a = np.histogram(cur, edges)[0] / len(cur)
    e = np.clip(e, 1e-4, None)
    a = np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def bocpd_last(x, hazard=1 / 250):
    """Probability of a change 'now' after Adams-MacKay."""
    mu = np.array([0.0]); kap = np.array([1.0])
    al = np.array([1.0]); be = np.array([1.0]); R = np.array([1.0])
    out = 0.0
    for t in range(len(x)):
        scale = np.sqrt(be * (kap + 1.0) / (al * kap))
        pred = stats.t.pdf(x[t], df=2.0 * al, loc=mu, scale=scale)
        grow = R * pred * (1.0 - hazard)
        cp = float(np.sum(R * pred * hazard))
        R = np.append(cp, grow)
        s = R.sum(); R = R / (s if s > 0 else 1.0)
        mu = np.append(0.0, (kap * mu + x[t]) / (kap + 1.0))
        k2 = np.append(1.0, kap + 1.0)
        al = np.append(1.0, al + 0.5)
        be = np.append(1.0, be + kap * (x[t] - mu[1:]) ** 2 / (2.0 * (kap + 1.0)))
        kap = k2
        if len(R) > 200:
            R = R[:200]; R = R / R.sum()
            mu, kap, al, be = mu[:200], kap[:200], al[:200], be[:200]
        out = 1.0 - float(R[-1]) if len(R) > 1 else 0.0
    return out


def cusum_stat(x):
    sd = x.std() + 1e-12
    k = 0.5 * sd
    gp = gm = 0.0; m = 0.0
    for v in x:
        gp = max(0.0, gp + v - k); gm = max(0.0, gm - v - k)
        m = max(m, gp, gm)
    return float(m / sd)


def wasser_shape(z, i):
    """OUR feature: distance between SCALED windows.
    Scaling removes the scale; only the shape remains.
    """
    a, b = z[i - WR:i], z[i - WB:i - WR]
    if a.std() < 1e-14 or b.std() < 1e-14:
        return 0.0
    return float(stats.wasserstein_distance((a - a.mean()) / a.std(),
                                            (b - b.mean()) / b.std()))


def auc(score, y):
    s, y = np.asarray(score, float), np.asarray(y, bool)
    if y.sum() < 15 or (~y).sum() < 15:
        return float("nan")
    o = np.argsort(s); rk = np.empty(len(s)); rk[o] = np.arange(1, len(s) + 1)
    return float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def logit_fit(X, y, iters=300, lr=0.25):
    """Logistic regression written out (no sklearn dependency)."""
    X = np.column_stack([np.ones(len(X)), X])
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        g = X.T @ (y - p) / len(y)
        h = (X * (p * (1 - p))[:, None]).T @ X / len(y) + 1e-4 * np.eye(X.shape[1])
        try:
            w += lr * np.linalg.solve(h, g)
        except np.linalg.LinAlgError:
            break
    return w


def logit_pred(w, X):
    X = np.column_stack([np.ones(len(X)), X])
    return 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))


FEATS = ["PSI", "KS", "BOCPD", "CUSUM", "vol-ratio", "recent breaches", "QWC shape"]


def main() -> None:
    panel = load_panel()
    print("=== R3: PREDICTING THE FAILURE OF A RISK MODEL ===")
    print(f"deployed model: conditional EVT (McNeil-Frey), the winner of R1")
    print(f"failure = {FAIL_BREACHES}+ breaches of the 99% VaR in {HORIZON} days "
          f"(leaving the Basel green zone; 2.5 are expected)")
    print(f"series: {len(panel)}\n")

    per, POOLX, POOLY, POOLS = {}, [], [], []
    t0 = time.time()
    for si, (nm, x) in enumerate(panel.items(), 1):
        n = len(x)
        sig, z = garch_path(x)
        # the deployed model and its breaches
        breach = np.zeros(n, int)
        for t in range(WARM, n - 1):
            q, _ = evt_qe(z[max(0, t - POOL + 1):t + 1], ALPHA)
            breach[t + 1] = int(x[t + 1] > sig[t + 1] * q)

        idx = np.arange(WARM + REF_W, n - HORIZON - 1)
        if len(idx) < 400:
            print(f"[{si:2d}/{len(panel)}] {nm:22s} too short")
            continue

        F = np.zeros((len(idx), len(FEATS)))
        y = np.zeros(len(idx), int)
        for k, t in enumerate(idx):
            ref = z[t - REF_W - CUR_W + 1:t - CUR_W + 1]
            cur = z[t - CUR_W + 1:t + 1]
            F[k, 0] = psi(ref, cur)
            F[k, 1] = float(stats.ks_2samp(ref, cur).statistic)
            F[k, 2] = bocpd_last(z[t - CUR_W + 1:t + 1])
            F[k, 3] = cusum_stat(z[t - CUR_W + 1:t + 1])
            F[k, 4] = float(np.log(x[t - 59:t + 1].std() / (x[t - 249:t + 1].std() + 1e-15)))
            F[k, 5] = float(breach[t - 59:t + 1].sum())
            F[k, 6] = wasser_shape(z, t)
            # THE LABEL lies strictly in the FUTURE
            y[k] = int(breach[t + 1:t + 1 + HORIZON].sum() >= FAIL_BREACHES)

        per[nm] = {"n": int(len(idx)), "failure_rate": float(y.mean()),
                   "auc": {FEATS[j]: auc(F[:, j], y) for j in range(len(FEATS))}}
        POOLX.append(F); POOLY.append(y); POOLS += [nm] * len(idx)
        a = per[nm]["auc"]
        print(f"[{si:2d}/{len(panel)}] {nm:22s} failure {y.mean():5.1%} · "
              f"PSI {a['PSI']:.3f} |  breaches {a['recent breaches']:.3f} · "
              f"QWC {a['QWC shape']:.3f} ({time.time()-t0:.0f} s)")

    X = np.vstack(POOLX); Y = np.concatenate(POOLY); S = np.array(POOLS)
    names = list(per)

    print("\n" + "═" * 88)
    print("SINGLE FEATURES: AUC for predicting model failure")
    print("═" * 88)
    print(f"{'feature':<20}{'mean AUC':>13}{'median':>11}{'series >0.5':>13}")
    single = {}
    for j, f in enumerate(FEATS):
        v = np.array([per[s]["auc"][f] for s in names], float)
        v = v[np.isfinite(v)]
        single[f] = {"mean": float(v.mean()), "median": float(np.median(v)),
                     "share_above_half": float(np.mean(v > 0.5)), "n": int(len(v))}
        print(f"{f:<20}{v.mean():>13.3f}{np.median(v):>11.3f}{np.mean(v > 0.5):>12.0%}")

    print("\n" + "═" * 88)
    print("MAIN QUESTION: DO WE ADD ANYTHING TO WHAT THE BANK ALREADY HAS?")
    print("cross-validation OVER SERIES (trained on some, tested on others)")
    print("═" * 88)
    base_i = [FEATS.index("PSI"), FEATS.index("KS"), FEATS.index("recent breaches")]
    ours_i = base_i + [FEATS.index("QWC shape")]
    oob_b, oob_o, oob_y = [], [], []
    for s in names:
        tr, te = S != s, S == s
        if Y[tr].sum() < 30 or Y[te].sum() < 10:
            continue
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-12
        Xs = (X - mu) / sd
        oob_b.append(logit_pred(logit_fit(Xs[tr][:, base_i], Y[tr]), Xs[te][:, base_i]))
        oob_o.append(logit_pred(logit_fit(Xs[tr][:, ours_i], Y[tr]), Xs[te][:, ours_i]))
        oob_y.append(Y[te])
    ab = auc(np.concatenate(oob_b), np.concatenate(oob_y))
    ao = auc(np.concatenate(oob_o), np.concatenate(oob_y))
    per_s = []
    for b, o, yy in zip(oob_b, oob_o, oob_y):
        x1, x2 = auc(b, yy), auc(o, yy)
        if np.isfinite(x1) and np.isfinite(x2):
            per_s.append((x1, x2))
    p = float("nan")
    if len(per_s) >= 6:
        try:
            p = float(stats.wilcoxon([a for a, _ in per_s], [b for _, b in per_s]).pvalue)
        except ValueError:
            pass
    won = sum(1 for a, b in per_s if b > a)
    print(f"PSI + KS + recent breaches                 AUC = {ab:.4f}")
    print(f"the same + OUR shape feature               AUC = {ao:.4f}")
    print(f"GAIN                                    {ao - ab:+.4f}")
    print(f"series improved: {won}/{len(per_s)} · Wilcoxon p = {p:.4g}")
    sig_ = (p == p and p < 0.05 and won > len(per_s) / 2 and ao > ab)
    print(f"\n{'* SIGNIFICANT GAIN' if sig_ else 'x NO GAIN'}")

    OUT.write_text(json.dumps({
        "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
        "task": "predict whether a deployed conditional-EVT risk model will FAIL "
                f"supervisory backtesting ({FAIL_BREACHES}+ breaches of 99% VaR) over "
                f"the next {HORIZON} days",
        "why": "our only proven strength is detecting SHAPE change at constant "
               "variance; the deployed model already removes scale via GARCH, so its "
               "failures should be shape-driven — this is the task that matches the law",
        "competitors": "PSI (industry standard in model risk), KS, BOCPD, CUSUM, "
                       "vol-ratio, recent breaches (strong trivial baseline)",
        "single_feature_auc": single, "per_series": per,
        "incremental": {"baseline_auc": ab, "with_ours_auc": ao, "gain": ao - ab,
                        "series_improved": won, "of": len(per_s),
                        "wilcoxon_p": None if p != p else p, "significant": bool(sig_)},
    }, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"\nraw results: {OUT}\ntime: {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
