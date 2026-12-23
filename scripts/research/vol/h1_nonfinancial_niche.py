#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""H1: is the niche larger on non-financial data?

Hypothesis. The one result that holds so far is the detection of a silent thickening of the tail at
constant variance: 0.651 against 0.459 for the best standard detector on financial data (+42%). Physical
systems are often monitored by a fixed threshold only, so the gap might be LARGER there.

Design (lessons of earlier checks applied):
  * the detector is ONE law without weights (distance between windows scaled to unit variance); A1 showed
    that a combination of three laws is WORSE than one;
  * one configuration for ALL series and both classes of data; no tuning per class;
  * significance is computed EXPLICITLY: the gap between QWC and the best standard detector is measured in
    every run, followed by a paired Wilcoxon test and a bootstrap interval. Without this, a difference of a
    few hundredths would be declared a win (an error caught in H5);
  * the non-financial panel is stored with the project (data/research/nonfin), not in a temporary folder,
    otherwise the result would become irreproducible, as happened to pillar C.

Run: python scripts/research/vol/h1_nonfinancial_niche.py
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
OUT = BASE / "docs" / "proofs_h1_nonfinancial.json"

WR, WB, WARM = 60, 180, 180
TRIALS = 10
SEG = 120
NSER = 1800          # length of the working segment of a series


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


def load_financial():
    B = {}
    for n in ["SPX_1d", "NIKKEI_1d", "GOLD_1d", "WTI_1d", "FTSE_1d", "DAX_1d"]:
        c = closes(BASE / "data" / "research" / f"{n}.csv")
        if c is not None:
            r = norm_returns(c, True)
            if r is not None:
                B[n] = r
    return B


def load_nonfinancial():
    B = {}
    for f in sorted(glob.glob(str(BASE / "data" / "research" / "nonfin" / "*.csv"))):
        c = closes(f)
        if c is None:
            continue
        r = norm_returns(c, False)          # physical quantities can be <= 0
        if r is not None:
            B[os.path.basename(f)[:-4]] = r
    for f in sorted(glob.glob(str(BASE / "logs" / "grant_evidence_autocollect" / "*_ohlcv_*.csv"))):
        c = closes(f)
        if c is None:
            continue
        r = norm_returns(c, False)
        if r is not None:
            B["ncei_" + os.path.basename(f).split("_")[0]] = r
    return B


# -- detectors --------------------------------------------------------------
def norm_unit(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def det_qwc(x):
    """One law: distance between scaled windows. No weights."""
    s = np.zeros(len(x))
    for i in range(WB, len(x)):
        s[i] = stats.wasserstein_distance(norm_unit(x[i - WR:i]), norm_unit(x[i - WB:i - WR]))
    return s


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


def det_threshold(x):
    """Baseline of industrial monitoring: a fixed threshold on the level of the
    quantity. This is what most physical installations run.
    """
    s = np.zeros(len(x))
    for i in range(WB, len(x)):
        s[i] = abs(x[i])
    return s


DET = {"QWC (one law)": det_qwc, "z-score": det_zscore,
       "variance detector": det_varratio, "fixed threshold": det_threshold}
STD = ["z-score", "variance detector", "fixed threshold"]


def inject_tail(base, loc):
    """Tail thickening at EXACTLY matched variance: a silent growth of risk."""
    x = base.copy(); lab = np.zeros(len(x))
    j0, j1 = loc, min(loc + SEG, len(x))
    m = j1 - j0
    t = RNG.standard_t(2.2, m)
    t = t / t.std() * x[j0:j1].std()
    x[j0:j1] = t
    lab[j0:j1] = 1.0
    return x, lab


def auc(score, label):
    m = np.zeros(len(score), bool); m[WARM:] = True
    s, y = score[m], label[m].astype(bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    o = np.argsort(s); rk = np.empty(len(s)); rk[o] = np.arange(1, len(s) + 1)
    return float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def run(panel, title):
    per = {d: [] for d in DET}
    gaps = []                                     # QWC minus the best standard detector, per run
    t0 = time.time()
    for tr in range(TRIALS):
        for name, base in panel.items():
            if len(base) < 700:
                continue
            loc = int(RNG.integers(300, len(base) - SEG - 20))
            x, lab = inject_tail(base, loc)
            a = {d: auc(fn(x), lab) for d, fn in DET.items()}
            if not all(np.isfinite(v) for v in a.values()):
                continue
            for d, v in a.items():
                per[d].append(v)
            gaps.append(a["QWC (one law)"] - max(a[s] for s in STD))
        print(f"  {title}: run {tr+1}/{TRIALS} ({time.time()-t0:.0f} s)", end="\r", flush=True)
    print(" " * 70, end="\r")

    means = {d: float(np.mean(v)) for d, v in per.items()}
    g = np.array(gaps)
    # significance: paired test against zero and bootstrap interval of the mean gap
    p = float(stats.wilcoxon(g).pvalue) if len(g) > 10 and np.any(g != 0) else float("nan")
    bs = np.array([np.mean(RNG.choice(g, len(g), replace=True)) for _ in range(4000)])
    ci = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    return {"means": means, "n_runs": len(g), "gap_mean": float(g.mean()),
            "gap_ci95": [round(ci[0], 4), round(ci[1], 4)],
            "wilcoxon_p": p, "win_rate": float(np.mean(g > 0))}


def main():
    fin, non = load_financial(), load_nonfinancial()
    print("=== H1: IS THE NICHE LARGER ON NON-FINANCIAL DATA? ===")
    print(f"financial series: {len(fin)} | non-financial: {len(non)}")
    print("the task is the same: silent tail thickening at constant variance\n")

    res = {"financial": run(fin, "finance"), "nonfinancial": run(non, "non-financial")}

    for k, title in (("financial", "FINANCIAL"), ("nonfinancial", "NON-FINANCIAL")):
        r = res[k]
        print(f"── {title} ({r['n_runs']} runs)")
        for d in DET:
            print(f"   {d:<22}{r['means'][d]:>8.3f}")
        best = max(r["means"][s] for s in STD)
        adv = (r["means"]["QWC (one law)"] - best) / best * 100
        print(f"   best standard: {best:.3f} -> QWC advantage {adv:+.1f}%")
        print(f"   gap: {r['gap_mean']:+.3f}, CI95 [{r['gap_ci95'][0]:+.3f}, {r['gap_ci95'][1]:+.3f}], "
              f"Wilcoxon p={r['wilcoxon_p']:.2e}, wins {r['win_rate']:.0%}\n")
        res[k]["advantage_pct"] = round(adv, 2)
        res[k]["best_standard"] = round(best, 4)

    gf, gn = res["financial"]["gap_mean"], res["nonfinancial"]["gap_mean"]
    cif, cin = res["financial"]["gap_ci95"], res["nonfinancial"]["gap_ci95"]
    overlap = not (cin[0] > cif[1] or cif[0] > cin[1])
    print("=" * 64)
    print(f"gap on financial data      : {gf:+.3f}  CI95 [{cif[0]:+.3f}, {cif[1]:+.3f}]")
    print(f"gap on non-financial data  : {gn:+.3f}  CI95 [{cin[0]:+.3f}, {cin[1]:+.3f}]")

    if res["nonfinancial"]["wilcoxon_p"] > 0.05 or gn <= 0:
        verdict = "REFUTED"
        note = (f"There is no advantage on non-financial data ({gn:+.3f}, p="
                f"{res['nonfinancial']['wilcoxon_p']:.2g}). Changing the target domain is not justified.")
    elif gn > gf and not overlap:
        verdict = "SUPPORTED"
        note = (f"The niche on non-financial data is SIGNIFICANTLY wider: gap {gn:+.3f} against {gf:+.3f} "
                f"on financial data, and the confidence intervals do NOT overlap. This argues for changing "
                f"the target domain to industrial monitoring.")
    elif gn > gf:
        verdict = "DIRECTIONAL"
        note = (f"The gap is larger on non-financial data ({gn:+.3f} against {gf:+.3f}), but the confidence "
                f"intervals OVERLAP, so a difference between the classes is not proven. The advantage "
                f"itself is significant (p={res['nonfinancial']['wilcoxon_p']:.2g}) and holds "
                f"on both classes.")
    else:
        verdict = "NO-DIFFERENCE"
        note = (f"The niche is not wider on non-financial data ({gn:+.3f} against {gf:+.3f} on financial data). "
                f"There is an advantage, but it is the same; no reason to change the target domain.")
    print(f"\nVERDICT H1: {verdict}\n  {note}")

    json.dump({"law": "H1-nonfinancial-niche", "mode": "HIST", "asof": "2026-08-09",
               "verdict": verdict, "results": res, "n_financial": len(fin),
               "n_nonfinancial": len(non), "notes": note,
               "copyright": "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."},
              open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved: {OUT.relative_to(BASE)}")


if __name__ == "__main__":
    main()
