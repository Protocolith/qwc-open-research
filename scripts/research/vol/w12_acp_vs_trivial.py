#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""WAVE 1.2: ACP against a trivial extension feature.

What was claimed. ACP (axiom A4) was called the "main predictor" with precision up to 0.96
(regime-dependent). The stated mechanism: rho <= 1 is an algebraic ceiling of amplitude; as
rho -> 1 a pullback becomes more likely.

Why the check is needed. First, the ceiling rho <= 1 holds BY CONSTRUCTION: it is an identity,
not a prediction. Second, "strongly extended, so expect a pullback" is classical mean
reversion, and a trivial extension feature does the same in ten lines. The figure 0.74-0.96 had
never been compared with anything.

Fair competitors (the same idea, done simply):
    extension-z   extension from the moving average in ATR units;
    rsi-like      normalised share of rises in the window (classical overbought/oversold);
    range-pos     position inside the recent range.

The event ("pullback") is defined BEFORE measurement and identically for all methods: a move of
the open price against the current wave direction at horizon H. The event is not adjusted to our
signal.

Metric: precision at an EQUAL alarm rate (otherwise precision can be inflated by raising fewer
alarms), plus AUC, which does not depend on the threshold.

Run: uv run python scripts/research/vol/w12_acp_vs_trivial.py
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

RNG = np.random.default_rng(20260809)
BASE = pathlib.Path(__file__).resolve().parents[3]
OUT = BASE / "docs" / "proofs_w12_acp.json"
API = __import__("os").environ.get("QWC_API_URL", "http://127.0.0.1:8000")
KEY_FILE = pathlib.Path(__import__("os").environ.get("QWC_API_KEY_FILE", "qwc_api_key.txt"))

H = 3                    # pullback horizon = the horizon at which the engine operates
WIN = 60
MAX_POINTS = 300
HOLDOUT = 0.35
ALERT_RATE = 0.20        # alarm rate, equal for all methods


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
    return out if len(out["close"]) > 4000 else None


def acp_state(bars, upto, key):
    """ACP state from the running service: amplitude extension and wave direction."""
    payload = {"instrument": "acp", "calibrated_at": "2026-08-09",
               "ohlcv": {k: v[:upto + 1] for k, v in bars.items()}}
    req = urllib.request.Request(f"{API}/v3/qwc/confidence",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json", "X-API-Key": key})
    try:
        b = json.load(urllib.request.urlopen(req, timeout=180))
    except (urllib.error.HTTPError, Exception):        # noqa: BLE001
        return None
    e, d = b.get("wave_extension"), b.get("wave_direction")
    if e is None or d is None or not math.isfinite(e) or d == 0:
        return None
    return float(e), int(d)


def trivial_signals(op, i):
    """Trivial extension features: the same idea, done simply."""
    w = op[max(0, i - WIN):i + 1]
    if len(w) < 20:
        return None
    ma = float(np.mean(w))
    atr = float(np.mean(np.abs(np.diff(w)))) + 1e-12
    ext_z = (op[i] - ma) / atr                              # extension from the mean in ATR
    up = float(np.mean(np.diff(w) > 0))                     # share of rises in the window
    lo, hi = float(np.min(w)), float(np.max(w))
    pos = (op[i] - lo) / (hi - lo + 1e-12)                  # position in the range
    return {"extension-z": abs(ext_z), "rsi-like": abs(up - 0.5) * 2.0,
            "range-pos": abs(pos - 0.5) * 2.0}, (1 if ext_z >= 0 else -1)


def precision_at_rate(score, event, rate):
    """Precision at a given alarm rate: a fair comparison of methods."""
    s, y = np.asarray(score, float), np.asarray(event, bool)
    k = max(1, int(len(s) * rate))
    idx = np.argsort(s)[::-1][:k]
    return float(np.mean(y[idx])), k


def auc_of(score, event):
    s, y = np.asarray(score, float), np.asarray(event, bool)
    if y.sum() < 10 or (~y).sum() < 10:
        return np.nan
    o = np.argsort(s); rk = np.empty(len(s)); rk[o] = np.arange(1, len(s) + 1)
    return float((rk[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def main():
    key = KEY_FILE.read_text().strip()
    try:
        urllib.request.urlopen(f"{API}/health", timeout=5)
    except Exception:                                       # noqa: BLE001
        sys.exit("the service on port 8010 does not respond")

    files = (sorted((BASE / "specs" / "calibration").glob("*.csv"))
             + sorted((BASE / "data" / "research").glob("*.csv"))
             + sorted((BASE / "data" / "research" / "nonfin").glob("*.csv")))
    series = [(f.stem, read_ohlcv(f)) for f in files]
    series = [(n, b) for n, b in series if b]

    print("=== WAVE 1.2: ACP AGAINST A TRIVIAL EXTENSION FEATURE ===")
    print(f"event: pullback against the wave direction over {H} bars")
    print(f"precision is computed at an equal alarm rate {ALERT_RATE:.0%}\n")

    METHODS = ["ACP (ours)", "extension-z", "rsi-like", "range-pos"]
    rows = {}
    pooled = {m: [] for m in METHODS}; pooled["event"] = []
    t0 = time.time()
    for name, bars in series:
        op = np.array(bars["open"], float)
        n = len(op)
        split = int(n * (1 - HOLDOUT))
        pts = list(range(split, n - H - 1))
        step = max(1, len(pts) // MAX_POINTS)
        pts = pts[::step][:MAX_POINTS]

        sc = {m: [] for m in METHODS}
        ev = []
        for j, i in enumerate(pts, 1):
            st = acp_state(bars, i, key)
            if st is None:
                continue
            ext, direction = st
            tv = trivial_signals(op, i)
            if tv is None:
                continue
            triv, _ = tv
            # event: a move AGAINST the wave direction at horizon H
            move = (op[i + H] - op[i]) / (abs(op[i]) + 1e-12)
            ev.append(bool(move * direction < 0))
            sc["ACP (ours)"].append(abs(ext))
            for m, v in triv.items():
                sc[m].append(v)
            if j % 40 == 0:
                print(f"  {name}: {j}/{len(pts)} ({time.time()-t0:.0f} s)", end="\r", flush=True)
        print(" " * 70, end="\r")
        if len(ev) < 60:
            print(f"  {name}: too few points ({len(ev)})")
            continue
        base = float(np.mean(ev))
        r = {"_n": len(ev), "_base_rate": round(base, 4)}
        for m in METHODS:
            p, k = precision_at_rate(sc[m], ev, ALERT_RATE)
            r[m] = {"precision": round(p, 4), "auc": round(auc_of(sc[m], ev), 4),
                    "alerts": k}
        rows[name] = r
        pooled["event"].extend(ev)
        for m in METHODS:
            pooled[m].extend(sc[m])
        print(f"── {name} (points {len(ev)}, pullback base rate {base:.3f})")
        for m in METHODS:
            print(f"   {m:<14} precision {r[m]['precision']:.3f}   AUC {r[m]['auc']:.3f}")
        print()

    if len(rows) < 3:
        sys.exit("too few series")

    names = list(rows)
    print("=" * 62)
    print(f"MEDIAN OVER {len(names)} SERIES (base rate "
          f"{np.median([rows[n]['_base_rate'] for n in names]):.3f})")
    med = {}
    for m in METHODS:
        pp = float(np.median([rows[n][m]["precision"] for n in names]))
        aa = float(np.median([rows[n][m]["auc"] for n in names]))
        med[m] = {"precision": pp, "auc": aa}
        print(f"  {m:<14} precision {pp:.3f}   AUC {aa:.3f}")

    best_triv = max(["extension-z", "rsi-like", "range-pos"],
                    key=lambda m: med[m]["precision"])

    # -- MAIN: pool over OBSERVATIONS, not over series; otherwise there is no power --
    ev_all = np.array(pooled["event"], bool)
    base_med = float(np.mean(ev_all))
    print(f"\nPOOL OVER OBSERVATIONS: {len(ev_all)} points, pullback base rate {base_med:.4f}")
    pool_prec = {}
    for m in METHODS:
        pp, kk = precision_at_rate(pooled[m], ev_all, ALERT_RATE)
        aa = auc_of(pooled[m], ev_all)
        pool_prec[m] = {"precision": round(pp, 4), "auc": round(aa, 4), "alerts": kk}
        print(f"  {m:<14} precision {pp:.4f}   AUC {aa:.4f}   (alarms {kk})")

    # bootstrap of the precision difference, ACP minus the best trivial feature, by observation
    sa = np.array(pooled["ACP (ours)"], float); sb = np.array(pooled[best_triv], float)
    n_obs = len(ev_all); k = max(1, int(n_obs * ALERT_RATE))
    diffs = []
    for _ in range(2000):
        idx = RNG.integers(0, n_obs, n_obs)
        e, a, b = ev_all[idx], sa[idx], sb[idx]
        ta = np.argsort(a)[::-1][:k]; tb = np.argsort(b)[::-1][:k]
        diffs.append(float(np.mean(e[ta]) - np.mean(e[tb])))
    diffs = np.array(diffs)
    d_mean = float(diffs.mean()); ci = [float(np.percentile(diffs, 2.5)),
                                        float(np.percentile(diffs, 97.5))]
    p = float(2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
    d = diffs
    lift_acp = pool_prec["ACP (ours)"]["precision"] - base_med
    lift_triv = pool_prec[best_triv]["precision"] - base_med
    med = pool_prec

    print(f"\nbest trivial feature: {best_triv}")
    print(f"ACP against it (pool): {d_mean:+.4f}  CI95 [{ci[0]:+.4f}, {ci[1]:+.4f}]  p={p:.3g}")
    print(f"lift over the base rate: ACP {lift_acp:+.4f}, trivial {lift_triv:+.4f}")
    print(f"CLAIMED EARLIER: precision 0.74-0.96")

    if p == p and p < 0.05 and d_mean > 0 and ci[0] > 0:
        verdict = "ACP-WINS"
        note = (f"ACP is significantly more precise than the best trivial feature ({d_mean:+.4f}, p={p:.3g}). "
                f"The 'main predictor' claim survives the check.")
    elif abs(d_mean) < 0.02 and (p != p or p >= 0.05):
        verdict = "PARITY-WITH-TRIVIAL"
        note = (f"PARITY with the trivial extension feature: difference {d_mean:+.4f}, "
                f"p={p:.3g}. The claimed precision is reachable with ten lines of code; "
                f"ACP is not confirmed as a separate advantage.")
    elif d_mean < 0:
        verdict = "TRIVIAL-WINS"
        note = (f"The trivial feature is MORE precise than ACP by {abs(d_mean):.4f} (p={p:.3g}). "
                f"The 'main predictor' claim is not confirmed.")
    else:
        verdict = "UNCLEAR"
        note = f"Difference {d_mean:+.4f}, p={p:.3g} : the conclusion is unstable."

    if lift_acp < 0.02:
        note += (f" SEPARATELY IMPORTANT: the lift of ACP over the event base rate is only "
                 f"{lift_acp:+.3f} , so the signal hardly separates the event from the background.")
    print(f"\nVERDICT 1.2: {verdict}\n  {note}")

    json.dump({"law": "W1.2-ACP-vs-trivial", "mode": "HIST", "asof": "2026-08-09",
               "verdict": verdict, "n_series": len(names), "horizon": H,
               "alert_rate": ALERT_RATE, "median": med,
               "base_rate_median": round(base_med, 4),
               "best_trivial": best_triv,
               "acp_minus_trivial": {"delta": round(float(d_mean), 4),
                                     "ci95": [round(c, 4) for c in ci], "p": p},
               "lift_over_base": {"acp": round(lift_acp, 4), "trivial": round(lift_triv, 4)},
               "per_series": rows, "notes": note,
               "copyright": "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."},
              open(OUT, "w"), indent=1, ensure_ascii=False)
    print(f"\nsaved: {OUT.relative_to(BASE)}")


if __name__ == "__main__":
    main()
