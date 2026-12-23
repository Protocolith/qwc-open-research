#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""H6: is the winning detector ours at all?

An uncomfortable question. H1 gave the first significant win, but the winner was ONE law, a distance between
windows scaled to unit variance. A1 had shown that it beats a combination of three functionals. So the simplest
component won. Would any textbook statistic in twenty lines reproduce the result?

Check: replace our quantity by STANDARD two-sample measures applied to the same scaled windows:

    KS        Kolmogorov-Smirnov
    CvM       Cramer-von Mises
    Anderson  Anderson-Darling (sensitive to tails)
    energy    energy distance
    kurt-diff difference of kurtosis (very naive)

If they all give the same result, the 'law' is a well-known technique. If our quantity is significantly
better, there is one specific technical choice that matters.

Run: python scripts/research/vol/h6_is_detector_proprietary.py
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
OUT = BASE / "docs" / "proofs_h6_detector_generic.json"

WR, WB, WARM, SEG, NSER = 60, 180, 180, 120, 1800
TRIALS = 8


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


def norm_returns(c, positive_only):
    c = c[np.isfinite(c)]
    if positive_only:
        c = c[c > 0]
        if len(c) < 900:
            return None
        r = np.diff(np.log(c))
    else:
        r = np.diff(c)
    r = r[np.isfinite(r)]
    if len(r) < 900 or r.std() == 0:
        return None
    return ((r - r.mean()) / r.std())[-NSER:]


def load_panel():
    B = {}
    for n in ["SPX_1d", "NIKKEI_1d", "GOLD_1d", "WTI_1d", "FTSE_1d", "DAX_1d"]:
        c = closes(BASE / "data" / "research" / f"{n}.csv")
        if c is not None:
            r = norm_returns(c, True)
            if r is not None:
                B["fin_" + n] = r
    for f in sorted(glob.glob(str(BASE / "data" / "research" / "nonfin" / "*.csv")))[:18]:
        c = closes(f)
        if c is None:
            continue
        r = norm_returns(c, False)
        if r is not None:
            B["non_" + os.path.basename(f)[:-4]] = r
    return B


def norm_unit(x):
    return (x - x.mean()) / (x.std() + 1e-12)


# -- two-sample measures: ours and the textbook ones -------------------------
def d_wasserstein(a, b):
    return stats.wasserstein_distance(a, b)


def d_ks(a, b):
    return stats.ks_2samp(a, b).statistic


def d_cvm(a, b):
    return stats.cramervonmises_2samp(a, b).statistic


def d_anderson(a, b):
    return stats.anderson_ksamp([a, b]).statistic


def d_energy(a, b):
    return stats.energy_distance(a, b)


def d_kurt(a, b):
    return abs((np.mean(a ** 4) - 3.0) - (np.mean(b ** 4) - 3.0))


MEASURES = {"QWC (Wasserstein)": d_wasserstein, "Kolmogorov-Smirnov": d_ks,
            "Cramer-von Mises": d_cvm, "Anderson-Darling": d_anderson,
            "energy distance": d_energy, "kurtosis difference": d_kurt}


def score_of(x, fn):
    s = np.zeros(len(x))
    for i in range(WB, len(x)):
        s[i] = fn(norm_unit(x[i - WR:i]), norm_unit(x[i - WB:i - WR]))
    return s


def inject_tail(base, loc):
    x = base.copy(); lab = np.zeros(len(x))
    j0, j1 = loc, min(loc + SEG, len(x))
    t = RNG.standard_t(2.2, j1 - j0)
    x[j0:j1] = t / t.std() * x[j0:j1].std()
    lab[j0:j1] = 1.0
    return x, lab


def auc(score, label):
    m = np.zeros(len(score), bool); m[WARM:] = True
    s, y = score[m], label[m].astype(bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    o = np.argsort(s); rk = np.empty(len(s)); rk[o] = np.arange(1, len(s) + 1)
    return float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def main():
    panel = load_panel()
    print("=== H6: IS THE WINNING DETECTOR SPECIFIC TO THIS PROJECT? ===")
    print(f"series: {len(panel)}  |  same task (silent tail thickening)")
    print("our quantity against TEXTBOOK measures on the same scaled windows\n")

    per = {m: [] for m in MEASURES}
    paired = {m: [] for m in MEASURES if m != "QWC (Wasserstein)"}
    t0 = time.time()
    for tr in range(TRIALS):
        for name, base in panel.items():
            loc = int(RNG.integers(300, len(base) - SEG - 20))
            x, lab = inject_tail(base, loc)
            a = {}
            for m, fn in MEASURES.items():
                try:
                    a[m] = auc(score_of(x, fn), lab)
                except Exception:                       # noqa: BLE001
                    a[m] = np.nan
            if not all(np.isfinite(v) for v in a.values()):
                continue
            for m, v in a.items():
                per[m].append(v)
            for m in paired:
                paired[m].append(a["QWC (Wasserstein)"] - a[m])
        print(f"  run {tr+1}/{TRIALS} ({time.time()-t0:.0f} s)", end="\r", flush=True)
    print(" " * 60, end="\r")

    means = {m: float(np.mean(v)) for m, v in per.items()}
    order = sorted(means, key=means.get, reverse=True)
    print(f"{'measure':<24}{'AUC':>8}   difference from ours (CI95, p)")
    res = {}
    for m in order:
        line = f"{m:<24}{means[m]:>8.3f}"
        if m in paired:
            g = np.array(paired[m])
            bs = np.array([np.mean(RNG.choice(g, len(g), replace=True)) for _ in range(3000)])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            p = float(stats.wilcoxon(g).pvalue) if np.any(g != 0) else float("nan")
            line += f"   {g.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  p={p:.3g}"
            res[m] = {"auc": round(means[m], 4), "gap_vs_qwc": round(float(g.mean()), 4),
                      "ci95": [round(float(lo), 4), round(float(hi), 4)],
                      "wilcoxon_p": p}
        else:
            res[m] = {"auc": round(means[m], 4)}
        print(line)

    # is our quantity significantly better than EACH textbook one?
    beaten = [m for m in paired
              if res[m]["wilcoxon_p"] == res[m]["wilcoxon_p"]
              and res[m]["wilcoxon_p"] < 0.05 and res[m]["gap_vs_qwc"] > 0]
    ties = [m for m in paired if m not in beaten]
    print(f"\nour quantity is SIGNIFICANTLY better than: {len(beaten)} of {len(paired)}")
    if ties:
        print(f"not better (within noise or worse) than: {', '.join(ties)}")

    best_other = max((m for m in paired), key=lambda m: means[m])
    if len(beaten) == len(paired):
        verdict = "SPECIFIC-CHOICE-MATTERS"
        note = (f"Our quantity is significantly better than ALL textbook measures. The specific technical "
                f"choice matters.")
    elif len(beaten) == 0:
        verdict = "GENERIC"
        note = (f"No significant win over the textbook measures. The best of them "
                f"({best_other}, AUC {means[best_other]:.3f}) does not differ from ours "
                f"({means['QWC (Wasserstein)']:.3f}). The winning detector is a WELL-KNOWN "
                f"technique; the value lies not in the method but in the set of checks, the calibration "
                f"and the refusal rules.")
    else:
        verdict = "PARTIALLY-SPECIFIC"
        note = (f"Our quantity is better than {len(beaten)} measures out of {len(paired)}, but not all: "
                f"{', '.join(ties)} are on a par. So what matters is not the choice of measure "
                f"but the class of approach (comparison of scaled windows).")
    print(f"\nVERDICT H6: {verdict}\n  {note}")

    json.dump({"law": "H6-detector-generic", "mode": "HIST", "asof": "2026-08-09",
               "verdict": verdict, "n_series": len(panel), "runs": len(per[order[0]]),
               "measures": res, "notes": note,
               "copyright": "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."},
              open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved: {OUT.relative_to(BASE)}")


if __name__ == "__main__":
    main()
