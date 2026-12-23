#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Download NAB, the Numenta Anomaly Benchmark: the first EXTERNAL check of QWC.

All earlier comparisons used OUR panels, so a reviewer may ask whether the panel was chosen to suit the method. NAB answers
this:
  - 58 labelled series: real cloud telemetry, traffic, industrial sensors, tweets and artificial controls;
  - the anomaly windows were labelled by a THIRD PARTY and published;
  - the scoring function is official and fixed;
  - THE RESULTS OF 12 COMPETITORS ARE PUBLISHED, from ARTime (74.85) and Numenta HTM (70.10) to skyline (35.69).

The data are public (NAB licence) and are only read here; nothing is redistributed.

Run: python scripts/research/bench/fetch_nab.py
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import subprocess
import time

BASE = pathlib.Path(__file__).resolve().parents[3]
OUT = BASE / "data" / "research" / "nab"
RAW = "https://raw.githubusercontent.com/numenta/NAB/master/"


def curl(url: str) -> str:
    return subprocess.run(["curl", "-sS", "--max-time", "90", "-A", "Mozilla/5.0", url],
                          capture_output=True, text=True, check=True).stdout


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("=== DOWNLOADING NAB (Numenta Anomaly Benchmark) ===")

    labels = json.loads(curl(RAW + "labels/combined_windows.json"))
    (OUT / "combined_windows.json").write_text(
        json.dumps(labels, ensure_ascii=False, indent=2), encoding="utf-8")
    results = json.loads(curl(RAW + "results/final_results.json"))
    (OUT / "published_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"labelled series: {len(labels)}")
    print(f"published competitors: {len(results)}\n")

    man = {"source": "github.com/numenta/NAB (read-only)",
           "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"), "series": {}}
    (OUT / "data").mkdir(exist_ok=True)
    for i, rel in enumerate(sorted(labels), 1):
        dst = OUT / "data" / rel.replace("/", "__")
        try:
            txt = curl(RAW + "data/" + rel)
        except Exception as exc:                                # noqa: BLE001
            print(f"  {rel:60s} ERROR {type(exc).__name__}")
            continue
        if len(txt) < 200 or not txt.lstrip().lower().startswith("timestamp"):
            print(f"  {rel:60s} unreadable, skipped")
            continue
        dst.write_text(txt, encoding="utf-8")
        n = txt.count("\n") - 1
        man["series"][rel] = {"n": n, "windows": len(labels[rel]),
                              "sha256_16": hashlib.sha256(dst.read_bytes()).hexdigest()[:16]}
        print(f"  [{i:2d}/{len(labels)}] {rel:58s} n={n:6d} windows={len(labels[rel])}")
        time.sleep(0.4)

    (OUT / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    tot = sum(v["windows"] for v in man["series"].values())
    print(f"\nseries downloaded: {len(man['series'])} |  anomaly windows in total: {tot}")


if __name__ == "__main__":
    main()
