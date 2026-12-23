#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Fetch ~15 non-trading domains from Open-Meteo (ERA5 + CAMS) and run the clock/MFDFA
experiment on REAL raw non-trading series. Confirms cross-domain: mechanism (business-time
clock) + honest domain-specific scaling H. No API key. Berlin coordinates."""
from __future__ import annotations
import os, sys, json, urllib.request, time
import numpy as np
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src", "python"))
LAT, LON = 52.52, 13.41
ARCH = "https://archive-api.open-meteo.com/v1/archive"
AIR = "https://air-quality-api.open-meteo.com/v1/air-quality"
SERIES = [  # (family, var, endpoint, start)
    ("meteo", "temperature_2m", ARCH, "2015-01-01"),
    ("atmo", "cloud_cover", ARCH, "2015-01-01"),
    ("atmo", "dew_point_2m", ARCH, "2015-01-01"),
    ("atmo", "relative_humidity_2m", ARCH, "2015-01-01"),
    ("atmo", "surface_pressure", ARCH, "2015-01-01"),
    ("atmo", "wind_speed_10m", ARCH, "2015-01-01"),
    ("agri", "soil_moisture_7_to_28cm", ARCH, "2015-01-01"),
    ("agri", "soil_temperature_7_to_28cm", ARCH, "2015-01-01"),
    ("hydro", "precipitation", ARCH, "2015-01-01"),
    ("energy", "shortwave_radiation", ARCH, "2015-01-01"),
    ("air", "pm2_5", AIR, "2016-01-01"),
    ("air", "pm10", AIR, "2016-01-01"),
    ("air", "ozone", AIR, "2016-01-01"),
    ("air", "carbon_monoxide", AIR, "2016-01-01"),
    ("air", "nitrogen_dioxide", AIR, "2016-01-01"),
]


def fetch(var, endpoint, start):
    url = f"{endpoint}?latitude={LAT}&longitude={LON}&start_date={start}&end_date=2023-12-31&hourly={var}"
    with urllib.request.urlopen(url, timeout=90) as r:
        d = json.load(r)
    v = np.array([x for x in d["hourly"][var] if x is not None], float)
    return v[np.isfinite(v)]


def loo_sigma(r, w=25):
    a2 = r ** 2; n = len(r); s = np.empty(n); cs = np.concatenate([[0], np.cumsum(a2)])
    for i in range(n):
        lo, hi = max(0, i - w), min(n, i + w + 1)
        s[i] = np.sqrt(max((cs[hi] - cs[lo] - a2[i]) / max(hi - lo - 1, 1), 1e-20))
    return s


def dfit(x):
    x = x[np.isfinite(x)]; z = (x - x.mean()) / (x.std() + 1e-12); return float(stats.t.fit(z, floc=0.0)[0])


def mfdfa_width(x, qs=np.arange(-4, 4.5, 1.0), order=1):
    N = len(x); Y = np.cumsum(x - x.mean())
    scales = np.unique(np.floor(np.logspace(np.log10(16), np.log10(N // 6), 12)).astype(int))
    Fq = np.zeros((len(qs), len(scales)))
    for si, s in enumerate(scales):
        seg = []
        for v in range(N // s):
            for w in (Y[v * s:(v + 1) * s], Y[N - (v + 1) * s:N - v * s]):
                t = np.arange(s); c = np.polyfit(t, w, order); seg.append(np.mean((w - np.polyval(c, t)) ** 2))
        F2 = np.array(seg)
        for qi, q in enumerate(qs):
            Fq[qi, si] = np.exp(0.5 * np.mean(np.log(F2 + 1e-30))) if abs(q) < 1e-6 else (np.mean(F2 ** (q / 2))) ** (1.0 / q)
    hq = np.array([np.polyfit(np.log(scales), np.log(Fq[qi] + 1e-30), 1)[0] for qi in range(len(qs))])
    return float(hq.max() - hq.min())


def hurst_vr(r):
    # variance-ratio Hurst on the increment series' cumulative
    P = np.cumsum(r); lags = [1, 2, 4, 8, 16, 32]
    tau = [np.std(P[l:] - P[:-l]) for l in lags]
    return float(np.polyfit(np.log(lags), np.log(tau), 1)[0])


def main():
    rows = []
    for fam, var, ep, start in SERIES:
        try:
            lvl = fetch(var, ep, start)
            r = np.diff(lvl)                       # increment (level series)
            r = r[np.isfinite(r)]
            if len(r) < 5000:
                print("SKIP short", var, len(r)); continue
            sig = loo_sigma(r); rb = (r / sig); rb = rb[np.isfinite(rb)]
            rows.append((fam, var, len(r), dfit(r), dfit(rb), mfdfa_width(r), mfdfa_width(rb), hurst_vr(r)))
            print("%-7s %-24s n=%6d df %4.1f->%4.1f  Dh %.2f->%.2f  H=%.2f" % rows[-1])
            time.sleep(0.5)
        except Exception as e:
            print("ERR", var, str(e)[:80])
    if not rows:
        return
    a = np.array([[x[3], x[4], x[5], x[6], x[7]] for x in rows])
    print("\n=== MEDIANS across %d non-trading domains ===" % len(rows))
    print("df raw=%.1f -> bizT=%.1f | MFDFA Dh raw=%.2f -> bizT=%.2f | Hurst H median=%.2f range[%.2f,%.2f]"
          % (np.median(a[:, 0]), np.median(a[:, 1]), np.median(a[:, 2]), np.median(a[:, 3]),
             np.median(a[:, 4]), a[:, 4].min(), a[:, 4].max()))
    bm = np.random.default_rng(1).normal(0, 1, 40000)
    print("BM control: df=%.0f Dh=%.2f H=%.2f (Gaussian/monofractal/½ expected)"
          % (dfit(bm), mfdfa_width(bm), hurst_vr(bm)))


if __name__ == "__main__":
    main()
