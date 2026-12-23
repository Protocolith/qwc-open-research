#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""CLOSING calibration-variance, and correcting my own measurement error.

On 2026-08-09 I measured the coverage of the corridor and got 0.828-0.886 for a stated 0.75, and a width twice that of the
baselines. I recorded this as an open discrepancy (calibration-variance) and as a loss in interval efficiency (H2).

The cause is in my own check. The corridor is built like this:

    corridor_half_width(snapshot, horizon=3, regime=r, coverage=0.75)
    displacement[i] = open_[i + horizon] - open_[i]

It is a corridor for the displacement of the OPEN OVER THREE BARS, while I checked close[i+1], the next bar and another
field. A three-bar corridor naturally covers a one-bar move much more often than 75% and is wider than one-bar baselines.

Therefore:
  * the calibration-variance discrepancy is explained and is not a defect of the engine;
  * the H2 conclusion '65% wider and 23% worse' was obtained on incomparable quantities and must be recomputed.

Both are done here: coverage at the CORRECT horizon, and a fair comparison with baselines that predict THE SAME quantity,
the three-bar displacement of the open.

Run: python scripts/research/vol/calibration_horizon_fix.py
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
import sys
import time
import urllib.error
import urllib.request

import numpy as np

BASE = pathlib.Path(__file__).resolve().parents[3]
OUT = BASE / "docs" / "proofs_calibration_horizon.json"
API = __import__("os").environ.get("QWC_API_URL", "http://127.0.0.1:8000")
KEY_FILE = pathlib.Path(__import__("os").environ.get("QWC_API_KEY_FILE", "qwc_api_key.txt"))

TARGET, HORIZON, WIN = 0.75, 3, 250
MAX_POINTS, HOLDOUT = 220, 0.35


def read_ohlcv(path):
    rows = list(csv.reader(open(path, newline="", encoding="utf-8-sig")))
    hdr = [c.strip().lower() for c in rows[0]]
    need = ("open", "high", "low", "close")
    if not all(c in hdr for c in need):
        return None
    idx = {c: hdr.index(c) for c in need}
    vi = hdr.index("tick_volume") if "tick_volume" in hdr else (
        hdr.index("volume") if "volume" in hdr else None)
    out = {k: [] for k in (*need, "tick_volume")}
    for r in rows[1:]:
        try:
            v = {c: float(r[idx[c]]) for c in need}
        except (ValueError, IndexError):
            continue
        if not all(math.isfinite(x) for x in v.values()):
            continue
        for c in need:
            out[c].append(v[c])
        vol = 1.0
        if vi is not None and vi < len(r):
            try:
                vol = abs(float(r[vi])) or 1.0
            except ValueError:
                pass
        out["tick_volume"].append(vol)
    return out if len(out["close"]) > 6000 else None


def qwc_corridor(bars, upto, key):
    payload = {"instrument": "horizonfix", "calibrated_at": "2026-08-09",
               "ohlcv": {k: v[:upto + 1] for k, v in bars.items()}}
    req = urllib.request.Request(f"{API}/v3/qwc/confidence",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", "X-API-Key": key})
    try:
        b = json.load(urllib.request.urlopen(req, timeout=180))
    except (urllib.error.HTTPError, Exception):        # noqa: BLE001
        return None
    lo, hi = b.get("corridor_low"), b.get("corridor_high")
    if lo is None or hi is None or not (math.isfinite(lo) and math.isfinite(hi)):
        return None
    return lo, hi


def baseline(op, i, kind, mult):
    """Interval for open[i+HORIZON] computed only from data up to i.
    The baseline predicts THE SAME quantity as the corridor, otherwise the comparison is unfair.
    """
    w = op[max(0, i - WIN):i + 1]
    if len(w) < 40:
        return None
    r = np.diff(np.log(w))
    if len(r) < 30:
        return None
    c = op[i]
    s3 = r.std() * math.sqrt(HORIZON)              # scaling to the horizon
    if kind == "gauss":
        return c * math.exp(-mult * s3), c * math.exp(mult * s3)
    if kind == "hist":
        d = np.log(op[max(0, i - WIN) + HORIZON:i + 1] / op[max(0, i - WIN):i + 1 - HORIZON])
        if len(d) < 30:
            return None
        med = float(np.median(d))
        lo = med + (float(np.quantile(d, (1 - TARGET) / 2)) - med) * mult
        hi = med + (float(np.quantile(d, 1 - (1 - TARGET) / 2)) - med) * mult
        return c * math.exp(lo), c * math.exp(hi)
    if kind == "ewma":
        lam = 0.94
        wts = lam ** np.arange(len(r))[::-1]
        s = math.sqrt(float(np.sum(wts * r ** 2) / np.sum(wts))) * math.sqrt(HORIZON)
        return c * math.exp(-mult * s), c * math.exp(mult * s)
    raise ValueError(kind)


def calibrate(op, idxs, kind):
    lo_m, hi_m = 0.05, 6.0
    for _ in range(40):
        mid = (lo_m + hi_m) / 2
        hit = tot = 0
        for i in idxs:
            iv = baseline(op, i, kind, mid)
            if iv is None:
                continue
            tot += 1
            hit += int(iv[0] <= op[i + HORIZON] <= iv[1])
        if tot == 0:
            return mid
        if hit / tot < TARGET:
            lo_m = mid
        else:
            hi_m = mid
    return (lo_m + hi_m) / 2


def interval_score(lo, hi, y, alpha):
    s = hi - lo
    if y < lo:
        s += 2 / alpha * (lo - y)
    elif y > hi:
        s += 2 / alpha * (y - hi)
    return s


def main():
    key = KEY_FILE.read_text().strip()
    try:
        urllib.request.urlopen(f"{API}/health", timeout=5)
    except Exception:                                   # noqa: BLE001
        sys.exit("the service on port 8010 does not respond")

    files = sorted((BASE / "specs" / "calibration").glob("*.csv")) + \
            sorted((BASE / "data" / "research").glob("*.csv"))
    series = [(f.stem, read_ohlcv(f)) for f in files]
    series = [(n, b) for n, b in series if b]

    print("=== CLOSING calibration-variance: THE CORRECT HORIZON ===")
    print(f"the corridor is built for the displacement of the open over {HORIZON} bars; earlier I checked close[i+1]")
    print(f"target coverage {TARGET:.0%}\n")
    alpha = 1 - TARGET
    allres = {}
    t0 = time.time()

    for name, bars in series:
        op = np.array(bars["open"], float)
        n = len(op)
        split = int(n * (1 - HOLDOUT))
        pts = list(range(split, n - HORIZON - 1))
        step = max(1, len(pts) // MAX_POINTS)
        pts = pts[::step][:MAX_POINTS]
        train = list(range(max(WIN + 5, split - 1200), split - HORIZON - 1))[::3]
        mult = {k: calibrate(op, train, k) for k in ("gauss", "hist", "ewma")}

        rows = []
        for j, i in enumerate(pts, 1):
            q = qwc_corridor(bars, i, key)
            if q is None:
                continue
            ivs = {k: baseline(op, i, k, mult[k]) for k in ("gauss", "hist", "ewma")}
            if any(v is None for v in ivs.values()):
                continue
            rows.append({"y": op[i + HORIZON], "qwc": q, **ivs})
            if j % 25 == 0:
                print(f"  {name}: {j}/{len(pts)} ({time.time()-t0:.0f} s)", end="\r", flush=True)
        print(" " * 70, end="\r")
        if len(rows) < 30:
            print(f"  {name}: too few points ({len(rows)})")
            continue

        res = {}
        for k in ("qwc", "gauss", "hist", "ewma"):
            cov = float(np.mean([r[k][0] <= r["y"] <= r[k][1] for r in rows]))
            wid = float(np.mean([(r[k][1] - r[k][0]) / r["y"] * 100 for r in rows]))
            sc = float(np.mean([interval_score(r[k][0], r[k][1], r["y"], alpha) / r["y"] * 100
                                for r in rows]))
            res[k] = {"coverage": round(cov, 4), "width_pct": round(wid, 4),
                      "interval_score": round(sc, 4)}
        res["_n"] = len(rows)
        allres[name] = res
        print(f"── {name} (points {len(rows)})")
        print(f"   {'method':<8}{'coverage':>11}{'width %':>11}{'interval score':>17}")
        for k in ("qwc", "gauss", "hist", "ewma"):
            v = res[k]
            print(f"   {k:<8}{v['coverage']:>11.3f}{v['width_pct']:>11.3f}{v['interval_score']:>17.3f}")
        bb = min(("gauss", "hist", "ewma"), key=lambda k: res[k]["interval_score"])
        d = (res["qwc"]["interval_score"] - res[bb]["interval_score"]) / res[bb]["interval_score"] * 100
        print(f"   against the best baseline ({bb}): interval score {d:+.1f}%\n")
        res["_delta_vs_best_pct"] = round(d, 2)

    if not allres:
        sys.exit("no results")

    names = list(allres)
    med = {k: {m: float(np.median([allres[n][k][m] for n in names]))
               for m in ("coverage", "width_pct", "interval_score")}
           for k in ("qwc", "gauss", "hist", "ewma")}
    bb = min(("gauss", "hist", "ewma"), key=lambda k: med[k]["interval_score"])
    dw = (med["qwc"]["width_pct"] - med[bb]["width_pct"]) / med[bb]["width_pct"] * 100
    ds = (med["qwc"]["interval_score"] - med[bb]["interval_score"]) / med[bb]["interval_score"] * 100
    cov_err = abs(med["qwc"]["coverage"] - TARGET) * 100

    print("=" * 66)
    print(f"MEDIAN OVER {len(names)} SERIES ({sum(allres[n]['_n'] for n in names)} points)")
    print(f"{'method':<8}{'coverage':>11}{'width %':>11}{'interval score':>17}")
    for k in ("qwc", "gauss", "hist", "ewma"):
        print(f"{k:<8}{med[k]['coverage']:>11.3f}{med[k]['width_pct']:>11.3f}{med[k]['interval_score']:>17.3f}")
    print(f"\nQWC calibration error: {cov_err:.2f} pp (it was 8-14 pp at the wrong horizon)")
    print(f"against the best baseline ({bb}): width {dw:+.1f}%, interval score {ds:+.1f}%")

    if cov_err <= 3:
        cal = "CLOSED"
        cal_note = (f"The discrepancy is fully explained: at the correct horizon the calibration "
                    f"error is {cov_err:.2f} pp. There was no defect of the engine but my "
                    f"measurement error (I checked close[i+1] against a 3-bar corridor).")
    else:
        cal = "STILL-OPEN"
        cal_note = (f"Even at the correct horizon the error is {cov_err:.2f} pp, so the discrepancy "
                    f"is explained only in part.")
    if ds < -5:
        eff = "QWC-BETTER"
    elif ds > 5:
        eff = "QWC-WORSE"
    else:
        eff = "PARITY"
    print(f"\nVERDICT calibration-variance: {cal}\n  {cal_note}")
    print(f"VERDICT H2 (recomputed at the same horizon): {eff} ({ds:+.1f}% interval score)")

    json.dump({"law": "calibration-horizon-fix", "mode": "HIST", "asof": "2026-08-09",
               "calibration_verdict": cal, "efficiency_verdict": eff,
               "horizon": HORIZON, "target": TARGET,
               "median": med, "best_baseline": bb,
               "coverage_error_pp": round(cov_err, 2),
               "width_delta_pct": round(dw, 2), "interval_score_delta_pct": round(ds, 2),
               "per_series": allres, "notes": cal_note,
               "copyright": "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."},
              open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved: {OUT.relative_to(BASE)}")


if __name__ == "__main__":
    main()
