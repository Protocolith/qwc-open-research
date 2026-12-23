#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Download SKAB, the Skoltech Anomaly Benchmark. It separates two readings of R4.

R4 (NAB) failed at the level of a coin toss. Two readings are possible:
  (1) the claim is wider than what was shown: the method detects changes of SHAPE, while NAB contains mostly point
      outliers and level shifts, for which it was not made;
  (2) the method is weaker than the internal checks suggested.

SKAB separates them. It is a real industrial testbed (pump, valve, vibration, current and temperature sensors) with TWO
labellings of the same experiments:
  - outlier: point anomalies (as in NAB);
  - changepoint: COLLECTIVE, REGIME anomalies; closing a valve changes the character of the signal for tens of seconds.

If we rise from the bottom of the table on the changepoint labels, (1) is right and the claim must be reworded for regime
changes. If we stay at noise level, (2) is right.

Published changepoint leaderboard (README of SKAB, from the authors' paper):
  MSCRED 32.42, Isolation forest 26.16, T-squared+Q 25.35, Conv-AE 23.61, LSTM-AE 23.51, T-squared 19.54, MSET 13.84,
  Vanilla AE 11.41, Vanilla LSTM 11.31, ArimaFD -0.09, null 0.00
The measure is the NAB scoring function (standard/LowFP/LowFN), the OFFICIAL protocol of SKAB, so the scorer checked in R4
is reused unchanged.

The data are public (GPL v3.0) and are only read here.

Run: python scripts/research/bench/fetch_skab.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import time

BASE = pathlib.Path(__file__).resolve().parents[3]
OUT = BASE / "data" / "research" / "skab"
RAW = "https://raw.githubusercontent.com/waico/SKAB/master/data/"

DIRS = {"valve1": 16, "valve2": 4, "other": 14, "anomaly-free": 1}
ANOMALY_FREE_NAME = "anomaly-free.csv"


def curl(url: str) -> str:
    return subprocess.run(["curl", "-sS", "--max-time", "60", "-A", "Mozilla/5.0", url],
                          capture_output=True, text=True, check=True).stdout


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== DOWNLOADING SKAB (Skoltech Anomaly Benchmark) ===\n")
    man = {"source": "github.com/waico/SKAB (read-only)",
           "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"), "files": {}}

    for d, n in DIRS.items():
        sub = OUT / d.replace("-", "_")
        sub.mkdir(exist_ok=True)
        names = [ANOMALY_FREE_NAME] if d == "anomaly-free" else [f"{i}.csv" for i in range(n)]
        for nm in names:
            url = RAW + d + "/" + nm
            try:
                txt = curl(url)
            except Exception as exc:                            # noqa: BLE001
                print(f"  {d}/{nm:12s} ERROR {type(exc).__name__}")
                continue
            if len(txt) < 200 or ";" not in txt.splitlines()[0]:
                print(f"  {d}/{nm:12s} unreadable, skipped")
                continue
            dst = sub / nm
            dst.write_text(txt, encoding="utf-8")
            n_rows = txt.count("\n") - 1
            has_cp = "changepoint" in txt.splitlines()[0]
            man["files"][f"{d}/{nm}"] = {"n": n_rows, "has_changepoint_col": has_cp,
                                         "sha256_16": hashlib.sha256(dst.read_bytes()).hexdigest()[:16]}
            print(f"  {d}/{nm:12s} n={n_rows:5d}  changepoint={'yes' if has_cp else 'no'}")
            time.sleep(0.3)

    (OUT / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nfiles downloaded: {len(man['files'])}")


if __name__ == "__main__":
    main()
