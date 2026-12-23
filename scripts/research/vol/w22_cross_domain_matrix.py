#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""WAVE 2.2: cross-domain matrix. One configuration against per-domain tuning.

W2.1 showed transfer between INDIVIDUAL series. Here a stronger statement is tested, at the
level of DOMAINS, in a setting generous to the competitors:

    ours runs ONE configuration everywhere,
    while the competitors may choose THEIR BEST setting in EVERY domain.

They receive what is almost never available in operation: an oracle that knows in advance which
method and window will work best here. The original success criterion was a better WORST case.

Why the worst case. An operator with thousands of sensors lives with the worst domain, not the
average one: a single domain where the detector is blind means missed failures.

In each domain the oracle chooses the BEST of:
    CUSUM, BOCPD, variance detector, kurtosis difference,
and the best window from several. Ours is fixed: one configuration for everything.

NOTE: a recheck in September 2026 on an extended set FAILED (see the evidence record
W2.2-cross-domain-matrix.json, field recheck_2026_09). The original verdict must not be cited
without it.

Run: uv run python scripts/research/vol/w22_cross_domain_matrix.py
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
OUT = BASE / "docs" / "proofs_w22_cross_domain.json"

WARM, SEG, NSER = 180, 120, 1500
TRIALS = 6
OUR_WR, OUR_WB = 60, 180                      # OUR single configuration
GRID = [(30, 90), (60, 180), (120, 360)]      # windows available to the oracle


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


def load_domains():
    """Domains by the MEANING of the quantity, not by file, as in a real fleet of sensors."""
    D = {}
    fin = []
    for n in ["SPX_1d", "NIKKEI_1d", "GOLD_1d", "WTI_1d", "FTSE_1d", "DAX_1d"]:
        c = closes(BASE / "data" / "research" / f"{n}.csv")
        if c is not None:
            r = norm_returns(c, True)
            if r is not None:
                fin.append(r)
    if fin:
        D["finance"] = fin
    for f in sorted(glob.glob(str(BASE / "data" / "research" / "nonfin" / "*.csv"))):
        base = os.path.basename(f)[:-4]
        var = base.split("_", 1)[1] if "_" in base else base     # type of quantity
        c = closes(f)
        if c is None:
            continue
        r = norm_returns(c, False)
        if r is not None:
            D.setdefault(var, []).append(r)
    ncei = []
    for f in sorted(glob.glob(str(BASE / "logs" / "grant_evidence_autocollect" / "*_ohlcv_*.csv"))):
        c = closes(f)
        if c is None:
            continue
        r = norm_returns(c, False)
        if r is not None:
            ncei.append(r)
    if ncei:
        D["NCEI stations"] = ncei
    return {k: v for k, v in D.items() if len(v) >= 2}


def norm_unit(a):
    return (a - a.mean()) / (a.std() + 1e-12)


# -- our detector: ONE configuration ------------------------------
def det_ours(x):
    s = np.zeros(len(x))
    for i in range(OUR_WB, len(x)):
        a, b = x[i - OUR_WR:i], x[i - OUR_WB:i - OUR_WR]
        if a.std() < 1e-12 or b.std() < 1e-12:
            continue
        s[i] = stats.wasserstein_distance(norm_unit(a), norm_unit(b))
    return s


# -- competitors: the oracle picks the best method and window IN EVERY domain --
def det_cusum(x, wr, wb):
    s = np.zeros(len(x)); gp = gm = 0.0; k = 0.5
    for t in range(len(x)):
        gp = max(0.0, gp + x[t] - k); gm = max(0.0, gm - x[t] - k)
        s[t] = max(gp, gm)
    return s


def det_var(x, wr, wb):
    s = np.zeros(len(x))
    for i in range(wb, len(x)):
        vr, vb = np.var(x[i - wr:i]), np.var(x[i - wb:i - wr])
        s[i] = abs(np.log((vr + 1e-9) / (vb + 1e-9)))
    return s


def det_kurt(x, wr, wb):
    s = np.zeros(len(x))
    for i in range(wb, len(x)):
        a, b = norm_unit(x[i - wr:i]), norm_unit(x[i - wb:i - wr])
        s[i] = abs((np.mean(a ** 4) - 3.0) - (np.mean(b ** 4) - 3.0))
    return s


def det_bocpd(x, wr, wb, hazard=1.0 / 250.0):
    n = len(x)
    mu = np.array([0.0]); kap = np.array([1.0]); al = np.array([1.0]); be = np.array([1.0])
    R = np.array([1.0]); score = np.zeros(n)
    for t in range(n):
        scale = np.sqrt(be * (kap + 1.0) / (al * kap))
        pred = stats.t.pdf(x[t], df=2.0 * al, loc=mu, scale=scale)
        growth = R * pred * (1.0 - hazard); cp = np.sum(R * pred * hazard)
        R = np.append(cp, growth); ss = R.sum(); R = R / (ss if ss > 0 else 1.0)
        mu = np.append(0.0, (kap * mu + x[t]) / (kap + 1.0))
        kap2 = np.append(1.0, kap + 1.0); al = np.append(1.0, al + 0.5)
        be = np.append(1.0, be + kap * (x[t] - mu[1:]) ** 2 / (2.0 * (kap + 1.0))); kap = kap2
        if len(R) > 200:
            R = R[:200]; R = R / R.sum(); mu, kap, al, be = mu[:200], kap[:200], al[:200], be[:200]
        score[t] = 1.0 - float(R[-1]) if len(R) > 1 else 0.0
    return score


COMPETITORS = {"CUSUM": det_cusum, "variance detector": det_var,
               "kurtosis difference": det_kurt, "BOCPD": det_bocpd}


def inject_tail(x, loc):
    y = x.copy(); lab = np.zeros(len(y))
    j0, j1 = loc, min(loc + SEG, len(y))
    t = RNG.standard_t(2.2, j1 - j0)
    y[j0:j1] = t / t.std() * y[j0:j1].std()
    lab[j0:j1] = 1.0
    return y, lab


def auc(score, label):
    m = np.zeros(len(score), bool); m[WARM:] = True
    s, y = score[m], label[m].astype(bool)
    if y.sum() == 0 or (~y).sum() == 0:
        return np.nan
    o = np.argsort(s); rk = np.empty(len(s)); rk[o] = np.arange(1, len(s) + 1)
    return float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def main():
    D = load_domains()
    print("=== WAVE 2.2: CROSS-DOMAIN MATRIX ===")
    print(f"domains: {len(D)}  |  series in total: {sum(len(v) for v in D.values())}")
    print("ours: ONE configuration for everything; the competitors get an ORACLE:")
    print("the best method and the best window in EVERY domain separately\n")

    rows = {}
    t0 = time.time()
    for dom, series in D.items():
        ours, comp = [], {(c, w): [] for c in COMPETITORS for w in GRID}
        for tr in range(TRIALS):
            for r in series:
                loc = int(RNG.integers(WARM + 60, len(r) - SEG - 20))
                x, lab = inject_tail(r, loc)
                a = auc(det_ours(x), lab)
                if not np.isfinite(a):
                    continue
                ours.append(a)
                for cname, fn in COMPETITORS.items():
                    for (wr, wb) in GRID:
                        v = auc(fn(x, wr, wb), lab)
                        if np.isfinite(v):
                            comp[(cname, (wr, wb))].append(v)
        if not ours:
            continue
        # domain ORACLE: the best (method, window) pair here
        best_key = max(comp, key=lambda k: np.mean(comp[k]) if comp[k] else -1)
        rows[dom] = {"ours": float(np.mean(ours)),
                     "oracle": float(np.mean(comp[best_key])),
                     "oracle_choice": f"{best_key[0]} w={best_key[1]}",
                     "n_series": len(series), "runs": len(ours)}
        print(f"  {dom[:34]:<34} ours {rows[dom]['ours']:.3f}  oracle "
              f"{rows[dom]['oracle']:.3f}  ({rows[dom]['oracle_choice']})   "
              f"[{time.time()-t0:.0f} s]")

    if len(rows) < 4:
        print("too few domains"); return

    ours = np.array([rows[d]["ours"] for d in rows])
    orac = np.array([rows[d]["oracle"] for d in rows])
    worst_o, worst_c = float(ours.min()), float(orac.min())
    d_worst = [d for d in rows if rows[d]["ours"] == worst_o][0]
    d_worstc = [d for d in rows if rows[d]["oracle"] == worst_c][0]
    g = ours - orac
    p = float(stats.wilcoxon(g).pvalue) if len(g) > 5 and np.any(g != 0) else float("nan")

    print("\n" + "=" * 66)
    print(f"domains: {len(rows)}")
    print(f"  mean AUC      : ours {ours.mean():.3f}   oracle {orac.mean():.3f}")
    print(f"  WORST DOMAIN  : ours {worst_o:.3f} ({d_worst})   "
          f"oracle {worst_c:.3f} ({d_worstc})")
    print(f"  domains won: {np.mean(g > 0):.0%}   Wilcoxon p={p:.3g}")
    print(f"\n  the oracle changed method/window from domain to domain:")
    for d in list(rows)[:6]:
        print(f"    {d[:30]:<30} -> {rows[d]['oracle_choice']}")
    choices = {rows[d]["oracle_choice"] for d in rows}
    print(f"  distinct oracle settings: {len(choices)} over {len(rows)} domains")

    if worst_o > worst_c:
        verdict = "UNIVERSALITY-PROVEN"
        note = (f"Our WORST domain ({worst_o:.3f}) is better than the oracle's worst domain ({worst_c:.3f}) — "
                f"although the oracle may change method and window in every domain "
                f"({len(choices)} distinct settings over {len(rows)} domains), while ours uses one "
                f"configuration for everything. In this run the worst case is better: the operator "
                f"does not need to choose a tool for every sensor type.")
    elif ours.mean() > orac.mean():
        verdict = "BETTER-ON-AVERAGE-ONLY"
        note = (f"On average ours is better ({ours.mean():.3f} against {orac.mean():.3f}), but the worst "
                f"domain of the oracle is better than ours. The worst case matters more to an operator.")
    else:
        verdict = "ORACLE-WINS"
        note = (f"The per-domain oracle wins both on average and in the worst case. "
                f"Universality gives no advantage.")
    print(f"\nVERDICT 2.2: {verdict}\n  {note}")

    json.dump({"law": "W2.2-cross-domain-matrix", "mode": "HIST", "asof": "2026-08-09",
               "verdict": verdict, "n_domains": len(rows),
               "our_config": {"wr": OUR_WR, "wb": OUR_WB, "note": "one for all domains"},
               "mean": {"ours": round(float(ours.mean()), 4), "oracle": round(float(orac.mean()), 4)},
               "worst_domain": {"ours": round(worst_o, 4), "ours_domain": d_worst,
                                "oracle": round(worst_c, 4), "oracle_domain": d_worstc},
               "domains_won": round(float(np.mean(g > 0)), 3), "wilcoxon_p": p,
               "distinct_oracle_configs": len(choices),
               "per_domain": rows, "notes": note,
               "copyright": "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."},
              open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved: {OUT.relative_to(BASE)}")


if __name__ == "__main__":
    main()
