#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""H10: did we improve the density law, or only reject Brownian motion?

Earlier records say: Brownian motion is rejected (boundary-BM), F is a Student-t with df 2.33 (F-family), the
Student branch of the GH family fits (F-GH). All compare with Brownian motion ITSELF. Rejecting it is no
achievement: everybody knows it is wrong, which is why GARCH, EWMA models, Student-t and EVT exist.

Honest question: **is our replacement better than what practitioners ALREADY use?**

Densities are compared OUT OF SAMPLE by mean log-likelihood per observation (higher is better; a proper scoring
rule):

  1 gauss             normal, unconditional; this is Brownian motion
  2 student           Student-t by ML, unconditional; the simplest standard replacement
  3 empirical-F       OUR measured density (kernel estimate), unconditional
  4 ewma+gauss        EWMA conditional variance + normal; the industry standard
  5 ewma+student      conditional variance + heavy tails; a strong modern standard
  6 ewma+empirical-F  conditional variance + OUR measured innovation shape, our best honest version

How to read the result:
  * if 3 beats 1, this only confirms that Brownian motion is wrong (already known);
  * if 6 beats 5, we REALLY improved the density law;
  * if 6 is about equal to 5, we reproduced standard practice by a longer route.

Everything is causal: parameters come from the training part, the EWMA variance is updated only from the past, and
the test uses the held-out tail.

Run: python scripts/research/vol/h10_density_vs_replacements.py
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import pathlib
import time

import numpy as np
from scipy import stats

RNG = np.random.default_rng(20260809)
BASE = pathlib.Path(__file__).resolve().parents[3]
OUT = BASE / "docs" / "proofs_h10_density.json"

HOLDOUT = 0.30
LAM = 0.94                      # RiskMetrics
FLOOR = 1e-12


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


def returns(path, positive_only):
    c = closes(path)
    if c is None:
        return None
    c = c[np.isfinite(c)]
    if positive_only:
        c = c[c > 0]
        if len(c) < 1500:
            return None
        r = np.diff(np.log(c))
    else:
        r = np.diff(c)
    r = r[np.isfinite(r)]
    if len(r) < 1500 or r.std() == 0:
        return None
    return r


def load_panel():
    B = {}
    for n in ["SPX_1d", "NIKKEI_1d", "GOLD_1d", "WTI_1d", "FTSE_1d", "DAX_1d"]:
        r = returns(BASE / "data" / "research" / f"{n}.csv", True)
        if r is not None:
            B["fin_" + n] = r
    for f in sorted(glob.glob(str(BASE / "data" / "research" / "nonfin" / "*.csv"))):
        r = returns(f, False)
        if r is not None:
            B["non_" + os.path.basename(f)[:-4]] = r
    return B


def ewma_sigma(r, lam=LAM, warm=250):
    """Causal conditional sigma: time t uses only the past."""
    s2 = np.full(len(r), np.nan)
    v = float(np.var(r[:warm]))
    for i in range(len(r)):
        s2[i] = v                                   # forecast for t made before t
        v = lam * v + (1 - lam) * r[i] ** 2
    return np.sqrt(np.maximum(s2, FLOOR))


def kde_logpdf(train_z, x, bw=None):
    """Kernel density estimate on standardised training residuals.
    This is the 'measured density': the shape comes from data and is not postulated.
    """
    z = np.asarray(train_z, float)
    z = z[np.isfinite(z)]
    n = len(z)
    if n < 100:
        return None
    if bw is None:                                  # Silverman rule with a robust scale
        s = min(z.std(), (np.percentile(z, 75) - np.percentile(z, 25)) / 1.349)
        bw = 0.9 * max(s, 1e-6) * n ** (-0.2)
    x = np.asarray(x, float)
    # log of a sum of kernels, numerically stable
    out = np.empty(len(x))
    B = 2000
    for k in range(0, len(x), B):
        d = (x[k:k + B, None] - z[None, :]) / bw
        m = -0.5 * d ** 2
        mx = m.max(axis=1, keepdims=True)
        out[k:k + B] = (mx[:, 0] + np.log(np.exp(m - mx).sum(axis=1))
                        - math.log(n) - math.log(bw) - 0.5 * math.log(2 * math.pi))
    return out


def evaluate(r):
    n = len(r)
    split = int(n * (1 - HOLDOUT))
    tr, te = r[:split], r[split:]
    sig = ewma_sigma(r)
    sig_tr, sig_te = sig[:split], sig[split:]

    res = {}
    # -- unconditional --------------------------------------------
    mu, sd = float(tr.mean()), float(tr.std())
    res["gauss"] = float(np.mean(stats.norm.logpdf(te, mu, sd)))

    df, loc, sc = stats.t.fit(tr)
    res["student"] = float(np.mean(stats.t.logpdf(te, df, loc, sc)))

    lp = kde_logpdf((tr - mu) / sd, (te - mu) / sd)
    res["empirical-F"] = float(np.mean(lp)) - math.log(sd) if lp is not None else np.nan

    # -- conditional (EWMA) ----------------------------------------
    z_tr = (tr - mu) / sig_tr
    z_te = (te - mu) / sig_te
    res["ewma+gauss"] = float(np.mean(stats.norm.logpdf(z_te, 0, z_tr.std())
                                      - np.log(sig_te)))
    d2, l2, s2 = stats.t.fit(z_tr)
    res["ewma+student"] = float(np.mean(stats.t.logpdf(z_te, d2, l2, s2) - np.log(sig_te)))

    lp2 = kde_logpdf(z_tr, z_te)
    res["ewma+empirical-F"] = (float(np.mean(lp2 - np.log(sig_te)))
                               if lp2 is not None else np.nan)
    return res


MODELS = ["gauss", "student", "empirical-F", "ewma+gauss", "ewma+student", "ewma+empirical-F"]


def main():
    panel = load_panel()
    print("=== H10: DID WE IMPROVE THE DENSITY LAW? ===")
    print(f"series: {len(panel)}  |  out of sample, mean log-likelihood per observation")
    print("higher is better; a proper scoring rule\n")

    rows = {}
    t0 = time.time()
    for name, r in panel.items():
        try:
            rows[name] = evaluate(r)
        except Exception as e:                          # noqa: BLE001
            print(f"  {name}: skipped ({str(e)[:40]})")
        print(f"  processed {len(rows)}/{len(panel)} ({time.time()-t0:.0f} s)", end="\r", flush=True)
    print(" " * 60, end="\r")

    # gains are computed RELATIVE to the Gaussian (BM), in nats per observation
    gains = {m: [] for m in MODELS}
    for name, d in rows.items():
        if not all(np.isfinite(d.get(m, np.nan)) for m in MODELS):
            continue
        for m in MODELS:
            gains[m].append(d[m] - d["gauss"])

    k = len(gains["gauss"])
    print(f"series in the summary: {k}\n")
    print(f"{'model':<20}{'gain over BM':>15}{'median':>12}   share of series better than BM")
    med = {}
    for m in MODELS:
        g = np.array(gains[m]); med[m] = float(np.median(g))
        print(f"{m:<20}{g.mean():>+15.4f}{med[m]:>+12.4f}{np.mean(g > 0):>22.0%}")

    # -- key comparisons --
    def paired(a, b):
        d = np.array(gains[a]) - np.array(gains[b])
        p = float(stats.wilcoxon(d).pvalue) if len(d) > 8 and np.any(d != 0) else float("nan")
        bs = np.array([np.mean(RNG.choice(d, len(d), replace=True)) for _ in range(4000)])
        return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], p

    d_bm, ci_bm, p_bm = paired("empirical-F", "gauss")
    d_std, ci_std, p_std = paired("ewma+empirical-F", "ewma+student")
    d_rm, ci_rm, p_rm = paired("ewma+empirical-F", "ewma+gauss")

    print(f"\n1. our density against BM (what we 'rejected'):")
    print(f"   {d_bm:+.4f} CI95 [{ci_bm[0]:+.4f}, {ci_bm[1]:+.4f}]  p={p_bm:.3g}")
    print(f"2. our density + conditional variance AGAINST THE STRONG STANDARD (ewma+student):")
    print(f"   {d_std:+.4f} CI95 [{ci_std[0]:+.4f}, {ci_std[1]:+.4f}]  p={p_std:.3g}")
    print(f"3. the same against RiskMetrics (ewma+gauss):")
    print(f"   {d_rm:+.4f} CI95 [{ci_rm[0]:+.4f}, {ci_rm[1]:+.4f}]  p={p_rm:.3g}")

    best = max(MODELS, key=lambda m: med[m])
    print(f"\nbest model by median gain: {best}")

    beats_bm = p_bm == p_bm and p_bm < 0.05 and d_bm > 0
    beats_std = p_std == p_std and p_std < 0.05 and d_std > 0 and ci_std[0] > 0
    if beats_std:
        verdict = "IMPROVED"
        note = (f"The density law is REALLY improved: our measured shape on top of conditional "
                f"variance beats the strong standard (ewma+student) by {d_std:+.4f} nats per "
                f"observation, CI95 [{ci_std[0]:+.4f}, {ci_std[1]:+.4f}], p={p_std:.3g}.")
    elif beats_bm:
        verdict = "ONLY-BEATS-BM"
        note = (f"Only the failure of BM is confirmed ({d_bm:+.4f}, p={p_bm:.3g}), which is "
                f"common knowledge. Against the strong standard (ewma+student) there is no gain "
                f"({d_std:+.4f}, p={p_std:.3g}). We did not improve the law but reproduced "
                f"standard practice by a longer route. The table shows the reason: the main "
                f"gain comes from CONDITIONAL VARIANCE, not from the shape.")
    else:
        verdict = "NO-IMPROVEMENT"
        note = (f"Our density is not even better than an unconditional Gaussian out of sample ({d_bm:+.4f}).")
    print(f"\nVERDICT H10: {verdict}\n  {note}")

    json.dump({"law": "H10-density-vs-replacements", "mode": "HIST", "asof": "2026-08-09",
               "verdict": verdict, "n_series": k, "holdout": HOLDOUT,
               "metric": "out-of-sample mean log-likelihood per observation (nats)",
               "mean_gain_vs_BM": {m: round(float(np.mean(gains[m])), 4) for m in MODELS},
               "median_gain_vs_BM": {m: round(med[m], 4) for m in MODELS},
               "ours_vs_BM": {"delta": round(d_bm, 4), "ci95": [round(c, 4) for c in ci_bm], "p": p_bm},
               "ours_vs_strong_standard": {"delta": round(d_std, 4),
                                           "ci95": [round(c, 4) for c in ci_std], "p": p_std},
               "ours_vs_riskmetrics": {"delta": round(d_rm, 4),
                                       "ci95": [round(c, 4) for c in ci_rm], "p": p_rm},
               "best_model": best, "per_series": rows, "notes": note,
               "copyright": "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."},
              open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved: {OUT.relative_to(BASE)}")


if __name__ == "__main__":
    main()
