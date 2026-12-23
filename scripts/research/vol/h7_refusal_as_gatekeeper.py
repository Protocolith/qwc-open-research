#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""H7: is the REFUSAL informative?

Nine checks asked whether QWC predicts better, and all answers were negative. But the engine has a property that had
never been tested: it **refuses to answer** on 25-55% of bars, and on a series without structure it refused 60 times
out of 60.

Hypothesis H7: if OTHER models are also worse where the engine is silent, QWC is not a predictor but a **detector of
model applicability**. This does not require beating anybody in accuracy, only that the refusal carries information.

MANDATORY CONTROL: refusal is almost certainly correlated with turbulence, and in turbulence everybody is wrong. So we
compare not only 'published against refused' but also with a TRIVIAL filter, 'refuse when recent volatility is in its
upper quartile'. If our refusal is no better than that, it has no value of its own.

Run: python scripts/research/vol/h7_refusal_as_gatekeeper.py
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
from scipy import stats

BASE = pathlib.Path(__file__).resolve().parents[3]
OUT = BASE / "docs" / "proofs_h7_refusal.json"
API = __import__("os").environ.get("QWC_API_URL", "http://127.0.0.1:8000")
KEY_FILE = pathlib.Path(__import__("os").environ.get("QWC_API_KEY_FILE", "qwc_api_key.txt"))

TARGET, HORIZON, WIN = 0.75, 3, 250
MAX_POINTS, HOLDOUT = 320, 0.35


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


def qwc_publishes(bars, upto, key):
    """True: the engine published a corridor; False: it refused (422 / not published)."""
    payload = {"instrument": "gatekeep", "calibrated_at": "2026-08-09",
               "ohlcv": {k: v[:upto + 1] for k, v in bars.items()}}
    req = urllib.request.Request(f"{API}/v3/qwc/confidence",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", "X-API-Key": key})
    try:
        b = json.load(urllib.request.urlopen(req, timeout=180))
    except urllib.error.HTTPError:
        return False
    except Exception:                                   # noqa: BLE001
        return None
    lo, hi = b.get("corridor_low"), b.get("corridor_high")
    return lo is not None and hi is not None and math.isfinite(lo) and math.isfinite(hi)


def ewma_interval(op, i, mult):
    """Another model: an EWMA interval for the same three-bar displacement of the open."""
    w = op[max(0, i - WIN):i + 1]
    if len(w) < 40:
        return None
    r = np.diff(np.log(w))
    if len(r) < 30:
        return None
    lam = 0.94
    wts = lam ** np.arange(len(r))[::-1]
    s = math.sqrt(float(np.sum(wts * r ** 2) / np.sum(wts))) * math.sqrt(HORIZON)
    c = op[i]
    return c * math.exp(-mult * s), c * math.exp(mult * s)


def calibrate(op, idxs):
    lo_m, hi_m = 0.05, 6.0
    for _ in range(40):
        mid = (lo_m + hi_m) / 2
        hit = tot = 0
        for i in idxs:
            iv = ewma_interval(op, i, mid)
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


def recent_vol(op, i):
    w = op[max(0, i - 60):i + 1]
    r = np.diff(np.log(w))
    return float(r.std()) if len(r) > 5 else float("nan")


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

    print("=== H7: IS THE REFUSAL OF THE ENGINE INFORMATIVE? ===")
    print("question: are OTHER models also worse where we are silent?")
    print("control: comparison with a trivial 'high volatility' filter\n")

    rows_all = []
    t0 = time.time()
    for name, bars in series:
        op = np.array(bars["open"], float)
        n = len(op)
        split = int(n * (1 - HOLDOUT))
        pts = list(range(split, n - HORIZON - 1))
        step = max(1, len(pts) // MAX_POINTS)
        pts = pts[::step][:MAX_POINTS]
        train = list(range(max(WIN + 5, split - 1200), split - HORIZON - 1))[::3]
        mult = calibrate(op, train)

        got = 0
        for j, i in enumerate(pts, 1):
            pub = qwc_publishes(bars, i, key)
            if pub is None:
                continue
            iv = ewma_interval(op, i, mult)
            if iv is None:
                continue
            y = op[i + HORIZON]
            rows_all.append({"series": name, "published": bool(pub),
                             "hit": bool(iv[0] <= y <= iv[1]),
                             "vol": recent_vol(op, i)})
            got += 1
            if j % 40 == 0:
                print(f"  {name}: {j}/{len(pts)} ({time.time()-t0:.0f} s)", end="\r", flush=True)
        print(" " * 70, end="\r")
        print(f"  {name}: collected {got} points")

    if len(rows_all) < 200:
        sys.exit(f"too few points: {len(rows_all)}")

    pub = [r for r in rows_all if r["published"]]
    ref = [r for r in rows_all if not r["published"]]
    print(f"\ntotal points {len(rows_all)}: published {len(pub)} ({len(pub)/len(rows_all):.0%}), "
          f"refusals {len(ref)}")
    if len(ref) < 40 or len(pub) < 40:
        sys.exit("one of the groups is too small for a conclusion")

    def cov(rs):
        return float(np.mean([r["hit"] for r in rs]))

    c_pub, c_ref = cov(pub), cov(ref)
    e_pub, e_ref = abs(c_pub - TARGET) * 100, abs(c_ref - TARGET) * 100
    # two-proportion test
    n1, n2 = len(pub), len(ref)
    x1, x2 = sum(r["hit"] for r in pub), sum(r["hit"] for r in ref)
    p_pool = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    z = (c_pub - c_ref) / se if se > 0 else 0.0
    p_two = float(2 * (1 - stats.norm.cdf(abs(z))))

    print(f"\n-- OTHER MODEL (EWMA), promised coverage {TARGET:.0%}")
    print(f"   where we PUBLISHED   : {c_pub:.3f}  (error {e_pub:.2f} pp, n={n1})")
    print(f"   where we REFUSED     : {c_ref:.3f}  (error {e_ref:.2f} pp, n={n2})")
    print(f"   difference of coverage {c_pub - c_ref:+.3f}, z={z:.2f}, p={p_two:.3g}")

    # -- control: trivial volatility filter with the SAME refusal rate --
    vols = np.array([r["vol"] for r in rows_all], float)
    share_ref = len(ref) / len(rows_all)
    thr = float(np.nanquantile(vols, 1 - share_ref))
    tpub = [r for r in rows_all if r["vol"] < thr]
    tref = [r for r in rows_all if r["vol"] >= thr]
    ct_pub, ct_ref = cov(tpub), cov(tref)
    print(f"\n-- CONTROL: trivial filter 'volatility in the top {share_ref:.0%}»")
    print(f"   passed                 : {ct_pub:.3f}  (error {abs(ct_pub-TARGET)*100:.2f} pp, n={len(tpub)})")
    print(f"   filtered out           : {ct_ref:.3f}  (error {abs(ct_ref-TARGET)*100:.2f} pp, n={len(tref)})")
    print(f"   difference of coverage {ct_pub - ct_ref:+.3f}")

    gain_qwc = e_ref - e_pub                       # how much better the other model is where we speak
    gain_triv = abs(ct_ref - TARGET) * 100 - abs(ct_pub - TARGET) * 100
    print(f"\n   gain from OUR refusal         : {gain_qwc:+.2f} pp")
    print(f"   gain from the TRIVIAL one     : {gain_triv:+.2f} pp")

    if p_two < 0.05 and gain_qwc > 0 and gain_qwc > gain_triv + 0.5:
        verdict = "SUPPORTED"
        note = (f"The refusal is informative AND does not reduce to a volatility filter: the other model "
                f"is better calibrated by {gain_qwc:.2f} pp where we publish (p={p_two:.3g}), "
                f"against {gain_triv:.2f} pp for the trivial filter. This does not require "
                f"beating anybody in accuracy: a detector of the applicability of other models.")
    elif p_two < 0.05 and gain_qwc > 0:
        verdict = "TRIVIALLY-EXPLAINED"
        note = (f"The refusal is informative ({gain_qwc:+.2f} pp, p={p_two:.3g}), BUT a trivial volatility "
                f"filter gives a similar result ({gain_triv:+.2f} pp). The same can be had "
                f"in an hour of work, so it has no value of its own.")
    else:
        verdict = "REFUTED"
        note = (f"The refusal is NOT informative about other models: difference of coverage {c_pub-c_ref:+.3f} "
                f"(p={p_two:.3g}). Where we are silent, other models work no worse.")
    print(f"\nVERDICT H7: {verdict}\n  {note}")

    json.dump({"law": "H7-refusal-gatekeeper", "mode": "HIST", "asof": "2026-08-09",
               "verdict": verdict, "target": TARGET, "horizon": HORIZON,
               "n_points": len(rows_all), "publish_rate": round(len(pub) / len(rows_all), 3),
               "foreign_model": "EWMA, calibrated on train to the same target",
               "coverage_where_published": round(c_pub, 4),
               "coverage_where_refused": round(c_ref, 4),
               "coverage_diff": round(c_pub - c_ref, 4), "z": round(z, 3), "p_value": p_two,
               "gain_qwc_pp": round(gain_qwc, 3), "gain_trivial_vol_filter_pp": round(gain_triv, 3),
               "notes": note,
               "copyright": "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."},
              open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved: {OUT.relative_to(BASE)}")


if __name__ == "__main__":
    main()
