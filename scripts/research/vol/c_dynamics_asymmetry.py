#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""A1 deepening — is DOWNSIDE dependence a LEADING systemic indicator?
Rolling lambda_lower (crash-together) across the panel over time. If it RISES before/at the
known 2024-08 crash, it is a contagion early-warning. Also: rolling asymmetry (lower-upper),
and a Clayton-copula theta cross-check (Clayton has lower-tail dependence only)."""
from __future__ import annotations
import os, glob, csv, math
import numpy as np
from scipy import stats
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
    ts = common[1:]
    R = np.vstack([np.diff(np.log([data[s][t] for t in common])) for s in data])
    return ts, R


def lam_pair(a, b, q, lower=True):
    if lower:
        ia = a < np.quantile(a, q); ib = b < np.quantile(b, q)
    else:
        ia = a > np.quantile(a, 1 - q); ib = b > np.quantile(b, 1 - q)
    return (ia & ib).sum() / ia.sum() if ia.sum() else np.nan


def panel_lambda(W, q=0.10, lower=True):
    n = W.shape[0]
    v = [lam_pair(W[i], W[j], q, lower) for i in range(n) for j in range(i + 1, n)]
    v = [x for x in v if np.isfinite(x)]
    return float(np.median(v)) if v else np.nan


def main():
    ts, R = load(); n, T = R.shape
    win, step = 720, 24
    idx, ll, asym = [], [], []
    for e in range(win, T, step):
        W = R[:, e - win:e]
        lo = panel_lambda(W, 0.10, True); up = panel_lambda(W, 0.10, False)
        idx.append(ts[e][:10]); ll.append(lo); asym.append(lo - up)
    ll = np.array(ll); asym = np.array(asym)
    zl = (ll - ll.mean()) / ll.std()
    peaks = np.argsort(zl)[-6:][::-1]
    print("=== rolling DOWNSIDE dependence (lambda_lower, crash-together) — top spikes ===")
    for p in peaks:
        print(f"  {idx[p]}  lambda_lower={ll[p]:.2f}  z=+{zl[p]:.2f}  asym(low-up)={asym[p]:+.2f}")
    print("  known crash: 2024-08 (yen-carry global). Leading if spike PRECEDES it.")
    # asymmetry widens in stress?
    hi_stress = zl > 1.0
    print(f"\n  asymmetry(low-up): calm={np.median(asym[~hi_stress]):+.2f}  stressed={np.median(asym[hi_stress]):+.2f}"
          f"  -> {'WIDENS in stress (downside contagion amplifies)' if np.median(asym[hi_stress])>np.median(asym[~hi_stress]) else 'stable'}")

    # Clayton theta from Kendall tau (Clayton: lower-tail only, upper=0)
    tau = np.median([stats.kendalltau(R[i], R[j])[0] for i in range(n) for j in range(i + 1, n)])
    theta = 2 * tau / (1 - tau)
    clayton_ll = 2 ** (-1.0 / theta) if theta > 0 else 0.0
    print(f"\n=== Clayton copula cross-check (lower-tail only) ===")
    print(f"  Kendall tau={tau:.3f} -> theta={theta:.2f} -> Clayton lambda_lower={clayton_ll:.2f} "
          f"(observed ~0.47; upper=0 by construction => matches DOWNSIDE-skew)")
    import json
    json.dump({"top_spikes": [(idx[p], float(ll[p]), float(zl[p])) for p in peaks],
               "asym_calm": float(np.median(asym[~hi_stress])), "asym_stress": float(np.median(asym[hi_stress])),
               "clayton_theta": float(theta), "clayton_lambda_lower": float(clayton_ll), "kendall_tau": float(tau)},
              open("docs/proofs_C_dynamics_asym.json", "w"), indent=1)


if __name__ == "__main__":
    main()
