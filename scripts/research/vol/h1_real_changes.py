#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""H1-real: does the niche hold on REAL changes, not on changes we planted?

This is the decisive check. Everything so far was obtained by inserting a piece of a Student-t distribution
into a series and asking whether the detector finds what we put there. Such a test proves that the instrument
works; it does NOT prove that changes of this kind occur in real data or that the instrument would catch them.

Nothing is planted here. The labels come from the data themselves:

  detector score at time t  uses ONLY the past [t-180, t];
  label                     is taken from the FUTURE [t, t+120];
  the windows do not overlap, so looking ahead is impossible by construction.

A real change of shape means that the future segment, scaled to unit variance, has a clearly different tail
heaviness from the past one, scaled likewise. The scaling is essential: otherwise we would catch an ordinary
volatility jump, which others detect well (and which, as L-LEAD showed, is unrelated to this method).

The threshold for 'clearly' is not tuned to the answer: it is the upper quartile of changes in each series,
that is, the 25% strongest real changes of shape.

The baselines are those used in practice. Significance is computed explicitly.

Run: python scripts/research/vol/h1_real_changes.py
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
OUT = BASE / "docs" / "proofs_h1_real.json"

WR, WB, FWD = 60, 180, 120
TOP_Q = 0.75            # the upper quartile of real shape changes is the 'event'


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
        if len(c) < 1200:
            return None
        r = np.diff(np.log(c))
    else:
        r = np.diff(c)
    r = r[np.isfinite(r)]
    if len(r) < 1200 or r.std() == 0:
        return None
    return (r - r.mean()) / r.std()


def load_panel():
    B = {}
    for n in ["SPX_1d", "NIKKEI_1d", "GOLD_1d", "WTI_1d", "FTSE_1d", "DAX_1d"]:
        c = closes(BASE / "data" / "research" / f"{n}.csv")
        if c is not None:
            r = norm_returns(c, True)
            if r is not None:
                B["fin_" + n] = r
    for f in sorted(glob.glob(str(BASE / "data" / "research" / "nonfin" / "*.csv"))):
        c = closes(f)
        if c is None:
            continue
        r = norm_returns(c, False)
        if r is not None:
            B["non_" + os.path.basename(f)[:-4]] = r
    for f in sorted(glob.glob(str(BASE / "logs" / "grant_evidence_autocollect" / "*_ohlcv_*.csv"))):
        c = closes(f)
        if c is None:
            continue
        r = norm_returns(c, False)
        if r is not None:
            B["non_ncei_" + os.path.basename(f).split("_")[0]] = r
    return B


def norm_unit(x):
    return (x - x.mean()) / (x.std() + 1e-12)


def tail_heaviness(x):
    """Tail heaviness AT UNIT VARIANCE: ratio of an extreme quantile to the mean
    deviation. Independent of scale by construction.
    """
    z = norm_unit(x)
    return float(np.quantile(np.abs(z), 0.98) / (np.mean(np.abs(z)) + 1e-12))


# -- detectors (the score at t uses only the past) -----------------------
def det_qwc(x, i):
    return stats.wasserstein_distance(norm_unit(x[i - WR:i]), norm_unit(x[i - WB:i - WR]))


def det_var(x, i):
    vr, vb = np.var(x[i - WR:i]), np.var(x[i - WB:i - WR])
    return abs(np.log((vr + 1e-9) / (vb + 1e-9)))


def det_zscore(x, i):
    return abs(x[i - 1])


def det_threshold(x, i):
    return float(np.max(np.abs(x[i - WR:i])))


DET = {"QWC (one law)": det_qwc, "variance detector": det_var,
       "z-score": det_zscore, "fixed threshold": det_threshold}
STD = ["variance detector", "z-score", "fixed threshold"]


def auc_of(scores, labels):
    s, y = np.asarray(scores), np.asarray(labels, bool)
    if y.sum() < 15 or (~y).sum() < 15:
        return np.nan
    o = np.argsort(s); rk = np.empty(len(s)); rk[o] = np.arange(1, len(s) + 1)
    return float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def main():
    panel = load_panel()
    fin = {k: v for k, v in panel.items() if k.startswith("fin_")}
    non = {k: v for k, v in panel.items() if k.startswith("non_")}
    print("=== H1-real: REAL CHANGES, NOTHING IS PLANTED ===")
    print(f"series: financial {len(fin)}, non-financial {len(non)}")
    print("labels come from the future window, the score only from the past; the windows do not overlap\n")

    out = {}
    t0 = time.time()
    for cls, pan in (("financial", fin), ("nonfinancial", non)):
        aucs = {d: [] for d in DET}
        gaps, prevalence = [], []
        for name, r in pan.items():
            n = len(r)
            idx = list(range(WB, n - FWD))
            if len(idx) < 300:
                continue
            step = max(1, len(idx) // 900)
            idx = idx[::step]
            # real change of shape: tail heaviness of the future against the past
            past = np.array([tail_heaviness(r[i - WB:i]) for i in idx])
            futr = np.array([tail_heaviness(r[i:i + FWD]) for i in idx])
            change = np.abs(futr - past)
            lab = change >= np.quantile(change, TOP_Q)
            prevalence.append(float(lab.mean()))
            a = {}
            for d, fn in DET.items():
                sc = np.array([fn(r, i) for i in idx])
                a[d] = auc_of(sc, lab)
            if not all(np.isfinite(v) for v in a.values()):
                continue
            for d, v in a.items():
                aucs[d].append(v)
            gaps.append(a["QWC (one law)"] - max(a[s] for s in STD))
            print(f"  {cls}: {name[:34]:<34} ({time.time()-t0:.0f} s)", end="\r", flush=True)
        print(" " * 78, end="\r")

        if not gaps:
            continue
        g = np.array(gaps)
        means = {d: float(np.mean(v)) for d, v in aucs.items()}
        bs = np.array([np.mean(RNG.choice(g, len(g), replace=True)) for _ in range(4000)])
        ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        p = float(stats.wilcoxon(g).pvalue) if len(g) > 5 and np.any(g != 0) else float("nan")
        best = max(means[s] for s in STD)
        adv = (means["QWC (one law)"] - best) / best * 100

        print(f"── {cls.upper()} ({len(g)} series, share of events {np.mean(prevalence):.0%})")
        for d in DET:
            print(f"   {d:<22}{means[d]:>8.3f}")
        print(f"   best standard {best:.3f} -> advantage {adv:+.1f}%")
        print(f"   gap {g.mean():+.4f}, CI95 [{ci[0]:+.4f}, {ci[1]:+.4f}], "
              f"p={p:.3g}, series won {np.mean(g > 0):.0%}\n")
        out[cls] = {"means": {k: round(v, 4) for k, v in means.items()},
                    "best_standard": round(best, 4), "advantage_pct": round(adv, 2),
                    "gap_mean": round(float(g.mean()), 4), "gap_ci95": [round(c, 4) for c in ci],
                    "wilcoxon_p": p, "series_won": round(float(np.mean(g > 0)), 3),
                    "n_series": len(g), "event_prevalence": round(float(np.mean(prevalence)), 3)}

    key = "nonfinancial" if "nonfinancial" in out else next(iter(out), None)
    if key is None:
        print("no results")
        return
    o = out[key]
    sig = o["wilcoxon_p"] == o["wilcoxon_p"] and o["wilcoxon_p"] < 0.05
    print("=" * 66)
    if sig and o["gap_mean"] > 0 and o["gap_ci95"][0] > 0:
        verdict = "SUPPORTED"
        note = (f"On REAL changes the advantage persists: gap {o['gap_mean']:+.4f}, "
                f"CI95 [{o['gap_ci95'][0]:+.4f}, {o['gap_ci95'][1]:+.4f}], p={o['wilcoxon_p']:.3g}. "
                f"The laboratory result carried over to data in which nothing was planted.")
    elif o["gap_mean"] > 0:
        verdict = "NOT-SIGNIFICANT"
        note = (f"The direction is in our favour ({o['gap_mean']:+.4f}), but it is not significant "
                f"(p={o['wilcoxon_p']:.3g}, CI95 [{o['gap_ci95'][0]:+.4f}, {o['gap_ci95'][1]:+.4f}]). "
                f"On real changes the advantage is NOT confirmed.")
    else:
        verdict = "REFUTED"
        note = (f"On real changes there is NO advantage ({o['gap_mean']:+.4f}). The H1 win "
                f"applies only to changes that we planted ourselves. This confines "
                f"the whole result to the laboratory.")
    print(f"VERDICT H1-real: {verdict}\n  {note}")

    json.dump({"law": "H1-real", "mode": "HIST", "asof": "2026-08-09", "verdict": verdict,
               "results": out, "notes": note,
               "design": ("no injection; label from forward window [t,t+120] as change in "
                          "variance-normalised tail heaviness vs past; detector score from "
                          "[t-180,t] only; windows disjoint; event = top quartile per series"),
               "copyright": "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."},
              open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved: {OUT.relative_to(BASE)}")


if __name__ == "__main__":
    main()
