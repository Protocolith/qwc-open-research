#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Measure C on NON-TRADING domains (Open-Meteo, Berlin, aligned hourly). Confirms the
dependence pillar is universal (not a market artifact). Same measures + BM control."""
from __future__ import annotations
import json, urllib.request
import numpy as np
from scipy import stats  # noqa
RNG = np.random.default_rng(20260729)
LAT, LON = 52.52, 13.41
ARCH = "https://archive-api.open-meteo.com/v1/archive"
AIR = "https://air-quality-api.open-meteo.com/v1/air-quality"
VARS = [("temperature_2m", ARCH), ("dew_point_2m", ARCH), ("relative_humidity_2m", ARCH),
        ("surface_pressure", ARCH), ("wind_speed_10m", ARCH),
        ("pm2_5", AIR), ("pm10", AIR), ("ozone", AIR)]
START = "2016-01-01"


def fetch(var, ep):
    url = f"{ep}?latitude={LAT}&longitude={LON}&start_date={START}&end_date=2023-12-31&hourly={var}"
    with urllib.request.urlopen(url, timeout=90) as r:
        d = json.load(r)
    t = d["hourly"]["time"]; v = d["hourly"][var]
    return {tt: vv for tt, vv in zip(t, v) if vv is not None}


def loo_sigma(r, w=25):
    a2 = r ** 2; n = len(r); s = np.empty(n); cs = np.concatenate([[0], np.cumsum(a2)])
    for i in range(n):
        lo, hi = max(0, i - w), min(n, i + w + 1)
        s[i] = np.sqrt(max((cs[hi] - cs[lo] - a2[i]) / max(hi - lo - 1, 1), 1e-20))
    return s


def clock_corr(ri, rj):
    return float(np.corrcoef(np.log(loo_sigma(ri) ** 2), np.log(loo_sigma(rj) ** 2))[0, 1])


def cojump(ri, rj, k=4.0):
    ji = np.abs(ri) > k * loo_sigma(ri); jj = np.abs(rj) > k * loo_sigma(rj)
    pi, pj = ji.mean(), jj.mean()
    return float((ji & jj).mean() / (pi * pj)) if pi and pj else None


def taildep(ri, rj, q=0.05):
    li = ri < np.quantile(ri, q); lj = rj < np.quantile(rj, q)
    return float((li & lj).sum() / li.sum()) if li.sum() else None


def med_pairs(fn, R):
    syms = list(R); out = []
    for i in range(len(syms)):
        for j in range(i + 1, len(syms)):
            v = fn(R[syms[i]], R[syms[j]])
            if v is not None and np.isfinite(v):
                out.append(v)
    return float(np.median(out)) if out else float("nan")


def main():
    series = {}
    for var, ep in VARS:
        try:
            series[var] = fetch(var, ep)
        except Exception as e:
            print("skip", var, str(e)[:50])
    common = sorted(set.intersection(*[set(d) for d in series.values()]))
    R = {}
    for var, d in series.items():
        x = np.array([d[t] for t in common], float)
        R[var] = np.diff(x)                     # increments (levels)
    print(f"non-trading aligned panel: {len(R)} vars, {len(common)} timestamps\n")
    real = {"clock": med_pairs(clock_corr, R), "cojump": med_pairs(cojump, R),
            "taildep": med_pairs(taildep, R)}
    m = len(next(iter(R.values())))
    BM = {f"BM{i}": RNG.normal(0, 1, m) for i in range(len(R))}
    bm = {"clock": med_pairs(clock_corr, BM), "cojump": med_pairs(cojump, BM),
          "taildep": med_pairs(taildep, BM)}
    print("=== NON-TRADING C ===")
    print(f"  clock synchrony : {real['clock']:+.3f} (BM {bm['clock']:+.3f})")
    print(f"  co-jumps        : {real['cojump']:.2f}x (BM {bm['cojump']:.2f}x)")
    print(f"  tail-dep lambda : {real['taildep']:.3f} (BM {bm['taildep']:.3f}, indep 0.05)")
    print(f"\nVERDICT: C {'UNIVERSAL (holds in non-trading too)' if real['taildep']>0.1 or real['clock']>0.1 else 'weak in non-trading'}")
    json.dump({"real": real, "bm": bm, "n_vars": len(R)},
              open("docs/proofs_C_nontrading.json", "w"), indent=1)


if __name__ == "__main__":
    main()
