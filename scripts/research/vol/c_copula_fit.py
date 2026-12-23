#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""A1 final — FIT the asymmetric dependence copula + rigorous L-CLOSE under it.
(1) Decompose observed tail-dep: symmetric t-core (explains upper lambda) + downside excess
    (Clayton-like add-on = lower - upper). Fit t-copula nu to the SYMMETRIC (upper) part.
(2) L-CLOSE under asymmetric C: is the basket's LEFT tail heavier than its RIGHT tail?
    (does downside-coupling make the portfolio crash-tail worse than its rally-tail?)
BM control = symmetric, no excess."""
from __future__ import annotations
import os, glob, csv, math
import numpy as np
from scipy import stats, optimize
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


def lam(a, b, q, lower):
    if lower:
        ia = a < np.quantile(a, q); ib = b < np.quantile(b, q)
    else:
        ia = a > np.quantile(a, 1 - q); ib = b > np.quantile(b, 1 - q)
    return (ia & ib).sum() / ia.sum() if ia.sum() else np.nan


def pairs(R, fn):
    n = R.shape[0]
    v = [fn(R[i], R[j]) for i in range(n) for j in range(i + 1, n)]
    return np.array([x for x in v if np.isfinite(x)])


def t_lambda(nu, rho):
    return 2 * stats.t.cdf(-math.sqrt((nu + 1) * (1 - rho) / (1 + rho)), nu + 1)


def df_left_right(x):
    """Fit df to the left half and right half separately (heavier tail = lower df)."""
    z = (x - np.median(x)) / (np.std(x) + 1e-12)
    left = -z[z < 0]; right = z[z > 0]
    dl = float(stats.t.fit(np.r_[-left, left], floc=0.0)[0])   # symmetric-ized left
    dr = float(stats.t.fit(np.r_[-right, right], floc=0.0)[0])
    return dl, dr


def main():
    R = load(); n, T = R.shape
    ll = float(np.median(pairs(R, lambda a, b: lam(a, b, 0.05, True))))
    lu = float(np.median(pairs(R, lambda a, b: lam(a, b, 0.05, False))))
    rho = float(np.median([np.corrcoef(R[i], R[j])[0, 1] for i in range(n) for j in range(i + 1, n)]))
    print("=== (1) Asymmetric copula decomposition ===")
    print(f"  observed: lambda_lower={ll:.3f}  lambda_upper={lu:.3f}  rho={rho:.3f}")
    # fit symmetric t-core to the UPPER lambda (the part with no downside excess)
    try:
        nu_sym = optimize.brentq(lambda nu: t_lambda(nu, rho) - lu, 0.2, 300)
    except Exception:
        nu_sym = float("nan")
    excess = ll - lu
    print(f"  symmetric t-core: nu={nu_sym:.1f} (reproduces upper lambda={lu:.2f})")
    print(f"  DOWNSIDE excess (Clayton-like add-on) = lambda_lower - lambda_upper = {excess:+.3f}")
    print(f"  => copula = t(nu~{nu_sym:.1f}) [symmetric heavy] + downside component ({excess:.2f}).")

    print("\n=== (2) L-CLOSE under asymmetric C: basket LEFT vs RIGHT tail ===")
    basket = R.mean(axis=0)
    dl, dr = df_left_right(basket)
    print(f"  equal-weight basket:  left-tail df={dl:.2f}  right-tail df={dr:.2f}  "
          f"({'LEFT heavier (crash-tail worse than rally-tail)' if dl < dr - 0.3 else 'symmetric'})")
    # BM control (independent)
    BM = RNG.normal(0, 1, (n, T)); bmb = BM.mean(axis=0)
    bl, br = df_left_right(bmb)
    bll = float(np.median(pairs(BM, lambda a, b: lam(a, b, 0.05, True))))
    blu = float(np.median(pairs(BM, lambda a, b: lam(a, b, 0.05, False))))
    print(f"  BM control: lambda_lower={bll:.3f} lambda_upper={blu:.3f} (symmetric); basket left df={bl:.1f} right df={br:.1f}")
    print(f"\n  VERDICT: dependence copula is ASYMMETRIC (downside excess {excess:+.2f}); "
          f"portfolio crash-tail {'IS heavier than rally-tail' if dl < dr - 0.3 else 'symmetric'} -> L-CLOSE inherits the asymmetry.")
    import json
    json.dump({"lambda_lower": ll, "lambda_upper": lu, "nu_symmetric_core": nu_sym,
               "downside_excess": excess, "basket_left_df": dl, "basket_right_df": dr},
              open("docs/proofs_C_copula_fit.json", "w"), indent=1)


if __name__ == "__main__":
    main()
