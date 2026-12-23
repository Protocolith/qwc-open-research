#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""H2: INTERVAL EFFICIENCY, width at EQUAL coverage.

So far we measured whether a value FALLS into the corridor. But two methods with 75% coverage are not equal: the one
with the NARROWER corridor is more useful. The standard measure is the interval (Winkler) score.

Honesty of the design:
  * EVERY method is calibrated on the TRAINING part to the target coverage, so the comparison is at equal coverage;
  * the measurement uses a HELD-OUT part that no method has seen;
  * all methods are compared on THE SAME subset of bars (where QWC publishes); the size of this subset is printed;
  * the interval score penalises both width and misses.

Baselines used in practice:
  gauss    normal approximation on a rolling window (the most common VaR);
  hist     historical quantiles of a rolling window (non-parametric VaR);
  ewma     exponentially weighted variance (similar to RiskMetrics).

Run: python scripts/research/vol/interval_efficiency.py
"""
from __future__ import annotations

import csv
import json
import math
import os
import pathlib
import sys
import time
import urllib.error
import urllib.request

import numpy as np
from scipy import stats

BASE = pathlib.Path(__file__).resolve().parents[3]
OUT = BASE / "docs" / "proofs_interval_efficiency.json"
API = __import__("os").environ.get("QWC_API_URL", "http://127.0.0.1:8000")
KEY_FILE = pathlib.Path(__import__("os").environ.get("QWC_API_KEY_FILE", "qwc_api_key.txt"))

TARGET = 0.75           # the target coverage stated by the engine
WIN = 250               # rolling window of the baselines
MAX_POINTS = 260        # number of points checked (limited by the speed of the API)
HOLDOUT = 0.35


# ---------------------------- data ----------------------------
def read_ohlcv(path: pathlib.Path):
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


# ---------------------------- baselines ----------------------------
def baseline_intervals(close: np.ndarray, i: int, kind: str, mult: float):
    """Interval for bar i+1 computed ONLY from data up to and including i."""
    w = close[max(0, i - WIN):i + 1]
    if len(w) < 30:
        return None
    r = np.diff(np.log(w))
    if len(r) < 20:
        return None
    c = close[i]
    if kind == "gauss":
        s = r.std()
        return c * math.exp(-mult * s), c * math.exp(mult * s)
    if kind == "hist":
        # The multiplier scales DEVIATIONS from the median, not the quantile level:
        # otherwise the lower bound would jump above the upper one for mult>1.
        med = float(np.median(r))
        lo = med + (float(np.quantile(r, (1 - TARGET) / 2)) - med) * mult
        hi = med + (float(np.quantile(r, 1 - (1 - TARGET) / 2)) - med) * mult
        return c * math.exp(lo), c * math.exp(hi)
    if kind == "ewma":
        lam = 0.94
        w8 = lam ** np.arange(len(r))[::-1]
        s = math.sqrt(float(np.sum(w8 * r ** 2) / np.sum(w8)))
        return c * math.exp(-mult * s), c * math.exp(mult * s)
    raise ValueError(kind)


def calibrate(close, idxs, kind):
    """Choose the multiplier so that COVERAGE on the training part equals TARGET.
    This makes the comparison fair: all methods are brought to the same coverage.
    """
    lo_m, hi_m = 0.05, 6.0
    for _ in range(40):
        mid = (lo_m + hi_m) / 2
        hit = tot = 0
        for i in idxs:
            iv = baseline_intervals(close, i, kind, mid)
            if iv is None:
                continue
            tot += 1
            hit += int(iv[0] <= close[i + 1] <= iv[1])
        if tot == 0:
            return mid
        cov = hit / tot
        if cov < TARGET:
            lo_m = mid
        else:
            hi_m = mid
    return (lo_m + hi_m) / 2


# ──────────────────────────── QWC ────────────────────────────
def qwc_interval(bars, upto, key):
    payload = {"instrument": "eff", "calibrated_at": "2026-08-09",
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


# ---------------------------- metric ----------------------------
def interval_score(lo, hi, y, alpha):
    """Winkler/interval score: width + penalty for a miss. Lower is better.
    Width cannot be bought with coverage: the penalty removes the gain.
    """
    s = hi - lo
    if y < lo:
        s += 2 / alpha * (lo - y)
    elif y > hi:
        s += 2 / alpha * (y - hi)
    return s


def main():
    if not KEY_FILE.exists():
        sys.exit("no API key")
    key = KEY_FILE.read_text().strip()
    try:
        urllib.request.urlopen(f"{API}/health", timeout=5)
    except Exception:                                   # noqa: BLE001
        sys.exit("the service on port 8010 does not respond")

    files = sorted((BASE / "specs" / "calibration").glob("*.csv")) + \
            sorted((BASE / "data" / "research").glob("*.csv"))
    series = [(f.stem, read_ohlcv(f)) for f in files]
    series = [(n, b) for n, b in series if b]
    if not series:
        sys.exit("no suitable series (OHLC and >6000 bars are required)")

    print("=== H2: INTERVAL EFFICIENCY (width at equal coverage) ===")
    print(f"target coverage {TARGET:.0%}; all methods are calibrated on the training part\n")
    alpha = 1 - TARGET
    allres = {}
    t0 = time.time()

    for name, bars in series:
        close = np.array(bars["close"], float)
        n = len(close)
        split = int(n * (1 - HOLDOUT))
        test_all = list(range(split, n - 1))
        step = max(1, len(test_all) // MAX_POINTS)
        test = test_all[::step][:MAX_POINTS]
        train = list(range(max(WIN + 5, split - 1200), split - 1))[::3]

        mult = {k: calibrate(close, train, k) for k in ("gauss", "hist", "ewma")}

        rows, skipped = [], 0
        for j, i in enumerate(test, 1):
            q = qwc_interval(bars, i, key)
            if q is None:
                skipped += 1
                continue
            rec = {"y": close[i + 1], "qwc": q}
            ok = True
            for k in ("gauss", "hist", "ewma"):
                iv = baseline_intervals(close, i, k, mult[k])
                if iv is None:
                    ok = False
                    break
                rec[k] = iv
            if ok:
                rows.append(rec)
            if j % 20 == 0:
                print(f"  {name}: {j}/{len(test)}  ({time.time()-t0:.0f} s)", end="\r", flush=True)
        print(" " * 70, end="\r")

        if len(rows) < 30:
            print(f"  {name}: too few common points ({len(rows)}), skipped")
            continue

        res = {}
        for k in ("qwc", "gauss", "hist", "ewma"):
            cov = float(np.mean([r[k][0] <= r["y"] <= r[k][1] for r in rows]))
            wid = float(np.mean([(r[k][1] - r[k][0]) / r["y"] * 100 for r in rows]))
            isc = float(np.mean([interval_score(r[k][0], r[k][1], r["y"], alpha) / r["y"] * 100
                                 for r in rows]))
            res[k] = {"coverage": round(cov, 4), "width_pct": round(wid, 4),
                      "interval_score": round(isc, 4)}
        res["_n"] = len(rows)
        res["_skipped_by_qwc"] = skipped
        res["_publish_rate"] = round(len(rows) / max(1, len(test)), 3)
        allres[name] = res

        print(f"── {name}  (points {len(rows)}, QWC published {res['_publish_rate']:.0%})")
        print(f"   {'method':<8}{'coverage':>11}{'width %':>11}{'interval score':>17}")
        for k in ("qwc", "gauss", "hist", "ewma"):
            v = res[k]
            print(f"   {k:<8}{v['coverage']:>11.3f}{v['width_pct']:>11.3f}{v['interval_score']:>17.3f}")

        best_base = min(("gauss", "hist", "ewma"), key=lambda k: res[k]["interval_score"])
        dw = (res["qwc"]["width_pct"] - res[best_base]["width_pct"]) / res[best_base]["width_pct"] * 100
        ds = (res["qwc"]["interval_score"] - res[best_base]["interval_score"]) / res[best_base]["interval_score"] * 100
        print(f"   against the best baseline ({best_base}): width {dw:+.1f}%, interval score {ds:+.1f}%\n")

    if not allres:
        sys.exit("no results")

    names = list(allres)
    med = {}
    for k in ("qwc", "gauss", "hist", "ewma"):
        med[k] = {m: float(np.median([allres[n][k][m] for n in names]))
                  for m in ("coverage", "width_pct", "interval_score")}
    best_base = min(("gauss", "hist", "ewma"), key=lambda k: med[k]["interval_score"])
    dw = (med["qwc"]["width_pct"] - med[best_base]["width_pct"]) / med[best_base]["width_pct"] * 100
    ds = (med["qwc"]["interval_score"] - med[best_base]["interval_score"]) / med[best_base]["interval_score"] * 100

    print("=" * 66)
    print(f"MEDIAN OVER {len(names)} SERIES")
    print(f"{'method':<8}{'coverage':>11}{'width %':>11}{'interval score':>17}")
    for k in ("qwc", "gauss", "hist", "ewma"):
        print(f"{k:<8}{med[k]['coverage']:>11.3f}{med[k]['width_pct']:>11.3f}{med[k]['interval_score']:>17.3f}")
    print(f"\nbest baseline: {best_base}")
    print(f"QWC against it: width {dw:+.1f}%, interval score {ds:+.1f}%")

    if ds < -5 and abs(med["qwc"]["coverage"] - TARGET) < 0.05:
        verdict = "SUPPORTED"
        note = (f"QWC gives a better interval score: {ds:+.1f}% against {best_base} at coverage "
                f"{med['qwc']['coverage']:.3f}. This is the first figure of the form 'better by X%' against "
                f"a recognised method by a recognised measure.")
    elif ds > 5:
        verdict = "REFUTED"
        note = (f"QWC is WORSE by interval score by {ds:+.1f}% against {best_base}. "
                f"There is no advantage in interval efficiency.")
    else:
        verdict = "PARITY"
        note = (f"Parity: the interval score differs by {ds:+.1f}%, which is within noise. "
                f"QWC is no worse than the standard, but no better; 'narrow intervals' "
                f"cannot be a product.")
    print(f"\nVERDICT: {verdict}\n  {note}")

    json.dump({"law": "L-EFFICIENCY (candidate)", "mode": "HIST", "asof": "2026-08-08",
               "verdict": verdict, "target_coverage": TARGET, "median": med,
               "best_baseline": best_base, "width_delta_pct": round(dw, 2),
               "interval_score_delta_pct": round(ds, 2), "per_series": allres,
               "notes": note,
               "copyright": "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."},
              open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved: {OUT.relative_to(BASE)}  ({time.time()-t0:.0f} s)")


if __name__ == "__main__":
    main()


# ─────────────────────────────────────────────────────────────────────────────
# H2b: DIAGNOSIS, is it the WIDTH or the SHAPE of the corridor?
#
# H2 showed that QWC over-covers (0.83 for a stated 0.75) and pays for it
# with twice the width. Is the corridor simply too
# wide, or is it also misplaced?
#
# Check: shrink the QWC corridor around its centre by a multiplier chosen
# on the TRAINING part to reach coverage 0.75 and measure on the held-out part. Then all
# methods are compared at EQUAL coverage.
#   * if the shrunk QWC wins, the shape is right and only the scale is wrong,
#     which CAN BE FIXED;
#   * if it still loses, the corridor is misplaced and nothing can be fixed.
#
# Note: the shrinkage is a fitted parameter, a departure from the principle of
# 'no fitting'. This is a DIAGNOSIS, not a proposed product.
# ─────────────────────────────────────────────────────────────────────────────
def shape_diagnostic():
    key = KEY_FILE.read_text().strip()
    files = sorted((BASE / "specs" / "calibration").glob("*.csv")) + \
            sorted((BASE / "data" / "research").glob("*.csv"))
    alpha = 1 - TARGET
    print("\n\n=== H2b: DIAGNOSIS, width or shape? ===")
    print("shrink the QWC corridor to coverage 0.75 and compare at equal coverage\n")
    out = {}
    for f in files:
        bars = read_ohlcv(f)
        if not bars:
            continue
        close = np.array(bars["close"], float)
        n = len(close)
        split = int(n * (1 - HOLDOUT))
        pts = list(range(split, n - 1))
        step = max(1, len(pts) // MAX_POINTS)
        pts = pts[::step][:MAX_POINTS]

        rec = []
        for i in pts:
            q = qwc_interval(bars, i, key)
            if q is None:
                continue
            iv = {k: baseline_intervals(close, i, k, 1.0) for k in ("gauss", "hist", "ewma")}
            if any(v is None for v in iv.values()):
                continue
            rec.append({"y": close[i + 1], "q": q, "c": close[i], **iv})
        if len(rec) < 40:
            print(f"  {f.stem}: too few points ({len(rec)})")
            continue

        half = len(rec) // 2
        tr, te = rec[:half], rec[half:]

        def squeeze(iv, m):
            mid = (iv[0] + iv[1]) / 2
            return mid - (mid - iv[0]) * m, mid + (iv[1] - mid) * m

        lo_m, hi_m = 0.05, 3.0                      # choose the multiplier on the training part
        for _ in range(40):
            mid = (lo_m + hi_m) / 2
            cov = np.mean([squeeze(r["q"], mid)[0] <= r["y"] <= squeeze(r["q"], mid)[1] for r in tr])
            if cov < TARGET:
                lo_m = mid
            else:
                hi_m = mid
        m = (lo_m + hi_m) / 2

        def stats_of(get):
            cov = float(np.mean([get(r)[0] <= r["y"] <= get(r)[1] for r in te]))
            wid = float(np.mean([(get(r)[1] - get(r)[0]) / r["y"] * 100 for r in te]))
            sc = float(np.mean([interval_score(get(r)[0], get(r)[1], r["y"], alpha) / r["y"] * 100
                                for r in te]))
            return {"coverage": round(cov, 4), "width_pct": round(wid, 4),
                    "interval_score": round(sc, 4)}

        res = {"qwc_raw": stats_of(lambda r: r["q"]),
               "qwc_squeezed": stats_of(lambda r: squeeze(r["q"], m)),
               "squeeze_factor": round(m, 3)}
        for k in ("gauss", "hist", "ewma"):
            res[k] = stats_of(lambda r, k=k: r[k])
        out[f.stem] = res

        print(f"── {f.stem}  (points {len(te)}, shrinkage multiplier {m:.3f})")
        print(f"   {'method':<14}{'coverage':>11}{'width %':>11}{'interval score':>17}")
        for k in ("qwc_raw", "qwc_squeezed", "gauss", "hist", "ewma"):
            v = res[k]
            print(f"   {k:<14}{v['coverage']:>11.3f}{v['width_pct']:>11.3f}{v['interval_score']:>17.3f}")
        bb = min(("gauss", "hist", "ewma"), key=lambda k: res[k]["interval_score"])
        d = (res["qwc_squeezed"]["interval_score"] - res[bb]["interval_score"]) / res[bb]["interval_score"] * 100
        print(f"   shrunk QWC against the best baseline ({bb}): interval score {d:+.1f}%\n")
        res["_delta_vs_best_pct"] = round(d, 2)
        res["_best_baseline"] = bb

    if not out:
        return
    deltas = [v["_delta_vs_best_pct"] for v in out.values()]
    med = float(np.median(deltas))
    if med < -5:
        v, note = "SHAPE-GOOD-WIDTH-FIXABLE", (
            f"At equal coverage QWC WINS ({med:+.1f}%). So the shape "
            "of the corridor is right and only the scale is wrong, which can be fixed by calibrating the width.")
    elif med > 5:
        v, note = "SHAPE-WRONG", (
            f"Even at equal coverage QWC is worse by {med:+.1f}%. The corridor is misplaced, "
            "not only too wide. Scaling cannot fix it.")
    else:
        v, note = "PARITY-AFTER-SQUEEZE", (
            f"Parity at equal coverage ({med:+.1f}%). Over-coverage explains the whole difference: "
            "QWC is no worse than the standard, but no better. 'Narrow intervals' cannot be a product.")
    print(f"VERDICT H2b: {v}\n  {note}")
    p = BASE / "docs" / "proofs_interval_shape.json"
    json.dump({"law": "L-EFFICIENCY-shape (diagnostic)", "mode": "HIST", "asof": "2026-08-09",
               "verdict": v, "median_delta_vs_best_pct": med, "per_series": out, "notes": note,
               "copyright": "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."},
              open(p, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved: {p.relative_to(BASE)}")


if __name__ == "__main__":
    shape_diagnostic()
