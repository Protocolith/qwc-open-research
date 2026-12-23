#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Extend 33 domains from more public sources: NASA OMNI (space weather), NOAA NDBC buoy
(ocean), OPSD (energy grid). Robust: take whatever fetches. Battery: df, dark, H + BM control."""
from __future__ import annotations
import gzip, io, urllib.request
import numpy as np
from scipy import stats
RNG = np.random.default_rng(20260729)


def get(url, gz=False):
    req = urllib.request.Request(url, headers={"User-Agent": "qwc-research"})
    raw = urllib.request.urlopen(req, timeout=120).read()
    return gzip.decompress(raw).decode("utf-8", "replace") if gz else raw.decode("utf-8", "replace")


def battery(name, x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    r = np.diff(x); r = r[np.isfinite(r)]
    if len(r) < 500:
        print(f"  {name:20s} too short ({len(r)})"); return
    z = (r - r.mean()) / (r.std() + 1e-12); thr = np.quantile(z, 0.01); e = z[z <= thr]
    dfv = float(stats.t.fit(z, floc=0.0)[0])
    dk = float(1 - (stats.norm.pdf(stats.norm.ppf(0.01)) / 0.01) / (-e.mean())) if len(e) > 1 else float("nan")
    P = np.cumsum(r); lags = [1, 2, 4, 8, 16, 32]
    H = float(np.polyfit(np.log(lags), np.log([np.std(P[l:] - P[:-l]) for l in lags]), 1)[0])
    print(f"  {name:20s} n={len(r):6d}  df={dfv:5.1f}  dark={dk:+.2f}  H={H:.2f}")


def nasa_omni():
    # OMNI2 hourly yearly .dat (fixed columns): field 25=flow speed(km/s), 24=proton density
    txt = get("https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_2022.dat")
    V, N = [], []
    for line in txt.splitlines():
        p = line.split()
        if len(p) > 25:
            try:
                v = float(p[24]); n = float(p[23])
                if v < 9000:
                    V.append(v)
                if n < 900:
                    N.append(n)
            except ValueError:
                pass
    return np.array(V), np.array(N)


def noaa_buoy():
    # NDBC station 41013 historical standard met 2022 (gz). WTMP col ~14, WVHT col ~8
    txt = get("https://www.ndbc.noaa.gov/view_text_file.php?filename=41013h2022.txt.gz&dir=data/historical/stdmet/", gz=True)
    WTMP, WVHT = [], []
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        p = line.split()
        if len(p) > 14:
            try:
                w = float(p[14]); h = float(p[8])
                if w < 90:
                    WTMP.append(w)
                if h < 90:
                    WVHT.append(h)
            except ValueError:
                pass
    return np.array(WTMP), np.array(WVHT)


def main():
    print("=== extend domains: NASA OMNI + NOAA buoy (real public) ===")
    try:
        V, N = nasa_omni()
        battery("solarwind_speed", V); battery("proton_density", N)
    except Exception as e:
        print("  NASA OMNI failed:", str(e)[:70])
    try:
        W, H = noaa_buoy()
        battery("ocean_sst", W); battery("ocean_waveheight", H)
    except Exception as e:
        print("  NOAA buoy failed:", str(e)[:70])
    print("  --- BM control ---")
    battery("BM", np.cumsum(RNG.normal(0, 1, 20000)))


if __name__ == "__main__":
    main()
