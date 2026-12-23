#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""WAVE 1.3: L-SHIFT against BOCPD, the actual standard for change-point detection.

Background. L-SHIFT had been compared with a z-score and a variance detector. Those are two
simple indicators, not the standard. The real competitors used in statistics and industrial
monitoring are:

    BOCPD          Bayesian online change-point detection (Adams and MacKay, 2007) with a
                   Gaussian likelihood and constant hazard; a modern standard.
    CUSUM          cumulative sums (Page, 1954); classical quality control, optimal for a shift
                   of the mean.
    Page-Hinkley   a CUSUM variant for drift; a standard in streaming learning.

Three types of change are tested, and each should suit some competitor; otherwise the
comparison is unfair:
    mean      shift of the mean (home ground of CUSUM and Page-Hinkley);
    variance  jump in variance (home ground of BOCPD with a Gaussian likelihood);
    tail      tail thickening at constant variance (our niche).

Metrics: detection AUC and detection DELAY at an equal false-alarm rate. In monitoring the
delay matters more than AUC, so both are reported.

Run: uv run python scripts/research/vol/w13_lshift_vs_bocpd.py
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
OUT = BASE / "docs" / "proofs_w13_lshift_bocpd.json"

WR, WB, WARM, SEG, NSER = 60, 180, 180, 120, 1500
TRIALS = 6
FALSE_RATE = 0.05          # false-alarm rate, equal for all methods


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
    for f in sorted(glob.glob(str(BASE / "data" / "research" / "nonfin" / "*.csv")))[:15]:
        c = closes(f)
        if c is None:
            continue
        r = norm_returns(c, False)
        if r is not None:
            B["non_" + os.path.basename(f)[:-4]] = r
    return B


# --------------------------- detectors ---------------------------
def norm_unit(a):
    return (a - a.mean()) / (a.std() + 1e-12)


def det_lshift(x):
    """Our L-SHIFT: distance between neighbouring windows, on normalised windows as the law
    defines it.
    """
    s = np.zeros(len(x))
    for i in range(WB, len(x)):
        a, b = x[i - WR:i], x[i - WB:i - WR]
        if a.std() < 1e-12 or b.std() < 1e-12:
            continue
        s[i] = stats.wasserstein_distance(norm_unit(a), norm_unit(b))
    return s


def det_bocpd(x, hazard=1.0 / 250.0):
    """BOCPD (Adams and MacKay) with a normal-gamma conjugate likelihood.
    Score = 1 - P(run length is maximal), the probability of a recent change.
    """
    n = len(x)
    mu0, kappa0, alpha0, beta0 = 0.0, 1.0, 1.0, 1.0
    mu = np.array([mu0]); kap = np.array([kappa0])
    al = np.array([alpha0]); be = np.array([beta0])
    R = np.array([1.0])
    score = np.zeros(n)
    for t in range(n):
        # Student predictive distribution for every run length
        scale = np.sqrt(be * (kap + 1.0) / (al * kap))
        pred = stats.t.pdf(x[t], df=2.0 * al, loc=mu, scale=scale)
        growth = R * pred * (1.0 - hazard)
        cp = np.sum(R * pred * hazard)
        R = np.append(cp, growth)
        s = R.sum()
        R = R / (s if s > 0 else 1.0)
        # update of the conjugate parameters
        mu_new = np.append(mu0, (kap * mu + x[t]) / (kap + 1.0))
        kap_new = np.append(kappa0, kap + 1.0)
        al_new = np.append(alpha0, al + 0.5)
        be_new = np.append(beta0, be + kap * (x[t] - mu) ** 2 / (2.0 * (kap + 1.0)))
        mu, kap, al, be = mu_new, kap_new, al_new, be_new
        if len(R) > 300:                        # truncate the tail for speed
            R = R[:300]; R = R / R.sum()
            mu, kap, al, be = mu[:300], kap[:300], al[:300], be[:300]
        score[t] = 1.0 - float(R[-1]) if len(R) > 1 else 0.0
    return score


def det_cusum(x, k=0.5):
    """CUSUM (Page): classical quality control, optimal for a shift of the mean."""
    s = np.zeros(len(x)); gp = gm = 0.0
    for t in range(len(x)):
        gp = max(0.0, gp + x[t] - k)
        gm = max(0.0, gm - x[t] - k)
        s[t] = max(gp, gm)
    return s


def det_page_hinkley(x, delta=0.005):
    """Page-Hinkley: a standard for drift detection in streaming learning."""
    s = np.zeros(len(x)); m = 0.0; mn = 0.0; run = 0.0
    for t in range(len(x)):
        run += 1
        m += (x[t] - m) / run
        cur = 0.0 if t == 0 else s[t - 1]
        val = cur + x[t] - m - delta
        mn = min(mn, val)
        s[t] = val - mn
    return s


DET = {"L-SHIFT (ours)": det_lshift, "BOCPD": det_bocpd,
       "CUSUM": det_cusum, "Page-Hinkley": det_page_hinkley}
STD = ["BOCPD", "CUSUM", "Page-Hinkley"]


def inject(base, kind, loc):
    x = base.copy(); lab = np.zeros(len(x))
    j0, j1 = loc, min(loc + SEG, len(x))
    if kind == "mean":
        x[j0:j1] = x[j0:j1] + 2.0
    elif kind == "variance":
        x[j0:j1] = x[j0:j1] * 3.0
    elif kind == "tail":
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


def delay(score, loc, label):
    """Detection delay at false-alarm rate FALSE_RATE, computed on the quiet part BEFORE the
    change.
    """
    pre = score[WARM:loc]
    if len(pre) < 50:
        return np.nan
    thr = float(np.quantile(pre, 1.0 - FALSE_RATE))
    post = score[loc:min(loc + SEG, len(score))]
    hits = np.where(post > thr)[0]
    return float(hits[0]) if len(hits) else float(SEG)     # not detected = maximum


def main():
    panel = load_panel()
    kinds = ["mean", "variance", "tail"]
    print("=== WAVE 1.3: L-SHIFT AGAINST BOCPD / CUSUM / PAGE-HINKLEY ===")
    print(f"series: {len(panel)}  |  change types: {len(kinds)}  |  repeats: {TRIALS}")
    print(f"delay is computed at an equal false-alarm rate {FALSE_RATE:.0%}\n")

    A = {k: {d: [] for d in DET} for k in kinds}
    D = {k: {d: [] for d in DET} for k in kinds}
    t0 = time.time()
    for tr in range(TRIALS):
        for name, base in panel.items():
            loc = int(RNG.integers(WARM + 60, len(base) - SEG - 20))
            for kind in kinds:
                x, lab = inject(base, kind, loc)
                for d, fn in DET.items():
                    sc = fn(x)
                    a = auc(sc, lab)
                    if np.isfinite(a):
                        A[kind][d].append(a)
                        D[kind][d].append(delay(sc, loc, lab))
        print(f"  run {tr+1}/{TRIALS} ({time.time()-t0:.0f} s)", end="\r", flush=True)
    print(" " * 60, end="\r")

    out = {}
    print(f"{'change':<12}" + "".join(f"{d:>17}" for d in DET))
    for kind in kinds:
        print(f"{kind:<12}" + "".join(f"{np.mean(A[kind][d]):>17.3f}" for d in DET) + "   AUC")
        print(f"{'':<12}" + "".join(f"{np.median(D[kind][d]):>17.0f}" for d in DET) + "      delay")
        best = max(STD, key=lambda s: np.mean(A[kind][s]))
        g = np.array(A[kind]["L-SHIFT (ours)"]) - np.array(A[kind][best])
        p = float(stats.wilcoxon(g).pvalue) if len(g) > 8 and np.any(g != 0) else float("nan")
        bs = np.array([np.mean(RNG.choice(g, len(g), replace=True)) for _ in range(3000)])
        ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        mark = "★" if (p == p and p < 0.05 and g.mean() > 0 and ci[0] > 0) else ""
        print(f"{'':<12}against the best ({best}): {g.mean():+.3f} "
              f"CI95 [{ci[0]:+.3f}, {ci[1]:+.3f}] p={p:.2g} {mark}\n")
        out[kind] = {"auc": {d: round(float(np.mean(A[kind][d])), 4) for d in DET},
                     "delay_median": {d: float(np.median(D[kind][d])) for d in DET},
                     "best_standard": best, "gap": round(float(g.mean()), 4),
                     "ci95": [round(c, 4) for c in ci], "p": p,
                     "significant_win": bool(mark)}

    wins = [k for k in kinds if out[k]["significant_win"]]
    tail_win = "tail" in wins
    print("=" * 70)
    print(f"types won significantly: {len(wins)} of {len(kinds)}  ({', '.join(wins) or '—'})")

    if tail_win and len(wins) >= 1:
        verdict = "WINS-IN-NICHE"
        note = (f"L-SHIFT is significantly better than the actual change-detection standard on "
                f"«{'», «'.join(wins)}'. The niche is confirmed against BOCPD, not only against "
                f"simple indicators.")
    elif wins:
        verdict = "WINS-ELSEWHERE"
        note = f"There is a win on '{'», «'.join(wins)}', but NOT in our niche 'tail'."
    else:
        verdict = "NO-WIN"
        note = ("Against the actual change-detection standard there is no advantage on any "
                "type, including our niche. The earlier wins over the z-score and the variance detector "
                "are explained by the weakness of those baselines, not by the strength of L-SHIFT.")
    print(f"\nVERDICT 1.3: {verdict}\n  {note}")

    json.dump({"law": "W1.3-LSHIFT-vs-BOCPD", "mode": "HIST", "asof": "2026-08-09",
               "verdict": verdict, "n_series": len(panel), "trials": TRIALS,
               "false_alarm_rate": FALSE_RATE, "by_change_type": out,
               "significant_wins": wins, "notes": note,
               "copyright": "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."},
              open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved: {OUT.relative_to(BASE)}")


if __name__ == "__main__":
    main()
