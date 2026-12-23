#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""A1: CAUSAL barometer test — is downside dependence LEADING (not just coincident)?
Trailing window ENDING at each date (past-only, no lookahead). Print lambda_lower trajectory
into the 2024-08-05 crash. If elevated on windows that END BEFORE 08-05 -> leading signal.
Honest: report whatever it is (leading / coincident)."""
from __future__ import annotations
import os, glob, csv
import numpy as np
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


def lam_lower(W, q=0.10):
    n = W.shape[0]; v = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = W[i], W[j]
            la = a < np.quantile(a, q); lb = b < np.quantile(b, q)
            if la.sum():
                v.append((la & lb).sum() / la.sum())
    return float(np.median(v)) if v else np.nan


def main():
    ts, R = load(); n, T = R.shape
    win = 480          # 20 trading-days trailing
    day = {t[:10]: i for i, t in enumerate(ts)}                 # last index per date
    # baseline over all trailing windows
    base = [lam_lower(R[:, e - win:e]) for e in range(win, T, 24)]
    mu, sd = np.median(base), np.std(base)
    print(f"baseline lambda_lower: median={mu:.3f} sd={sd:.3f} (trailing 20d, past-only)\n")
    print("=== CAUSAL trajectory into 2024-08-05 crash (window ENDS at date, no lookahead) ===")
    print(" date-end     lambda_lower   z     note")
    for d in ["2024-07-10","2024-07-17","2024-07-24","2024-07-31","2024-08-02","2024-08-04","2024-08-06","2024-08-09"]:
        # find last index <= that date
        cand = [i for t, i in day.items() if t <= d]
        if not cand:
            continue
        e = max(cand) + 1
        if e < win:
            continue
        ll = lam_lower(R[:, e - win:e]); z = (ll - mu) / sd
        note = "<-- crash 08-05" if d in ("2024-08-06","2024-08-09") else ("PRE-crash" if d <= "2024-08-04" else "")
        print(f" {d}    {ll:.3f}       {z:+.2f}  {note}")
    print("\nRead: if z rises ABOVE ~1 on windows ENDING before 08-05 -> LEADING; if only 08-06+ -> coincident.")


if __name__ == "__main__":
    main()
