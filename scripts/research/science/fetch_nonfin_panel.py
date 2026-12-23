#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Collect the NON-FINANCIAL panel for H1 and keep it WITH THE PROJECT.

On 2026-08-09 it turned out that both pillar C and the science pipeline had written data into the temporary folder of a past session that
no longer exists: 11 records of pillar C became irreproducible. To avoid this for H1, the panel is stored in data/research/nonfin/.

The open archive of Open-Meteo returns ALL variables of one location per request, so the whole collection takes 3 sequential
requests with a pause.

Run: python scripts/research/science/fetch_nonfin_panel.py
"""
from __future__ import annotations

import csv
import json
import pathlib
import time
import urllib.parse
import urllib.request

BASE = pathlib.Path(__file__).resolve().parents[3]
OUT = BASE / "data" / "research" / "nonfin"
API = "https://archive-api.open-meteo.com/v1/archive"

# Locations differ in climate and hemisphere so that the series are not
# copies of each other: temperate maritime, continental, subtropical.
SITES = [("berlin", 52.52, 13.41), ("chicago", 41.88, -87.63), ("sydney", -33.87, 151.21)]
VARS = ["temperature_2m_mean", "relative_humidity_2m_mean", "wind_speed_10m_max",
        "surface_pressure_mean", "cloud_cover_mean", "shortwave_radiation_sum",
        "soil_temperature_0_to_7cm_mean", "soil_moisture_0_to_7cm_mean",
        "et0_fao_evapotranspiration", "precipitation_sum"]
START, END = "2010-01-01", "2023-12-31"


def fetch(lat, lon):
    q = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "start_date": START, "end_date": END,
        "daily": ",".join(VARS), "timezone": "UTC"})
    with urllib.request.urlopen(f"{API}?{q}", timeout=120) as r:
        return json.load(r)


def to_ohlcv(times, values):
    """Scalar series -> bars. Open = previous value, range = |change|,
    so that a bar is not degenerate (the engine refuses a zero range).
    """
    rows = []
    prev = None
    for t, v in zip(times, values):
        if v is None:
            continue
        v = float(v)
        if prev is None:
            prev = v
            continue
        rows.append((t, prev, max(prev, v), min(prev, v), v, 1))
        prev = v
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    written = []
    for i, (name, lat, lon) in enumerate(SITES):
        if i:
            time.sleep(3)                      # pause between requests, out of care for the network
        print(f"request {i+1}/{len(SITES)}: {name} …", flush=True)
        d = fetch(lat, lon)
        times = d["daily"]["time"]
        for var in VARS:
            vals = d["daily"].get(var)
            if not vals:
                continue
            rows = to_ohlcv(times, vals)
            if len(rows) < 1500:
                continue
            # the engine does not accept series with a zero range on most bars
            span = sum(1 for r in rows if r[2] > r[3])
            if span < len(rows) * 0.5:
                continue
            p = OUT / f"{name}_{var}.csv"
            with open(p, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["time", "open", "high", "low", "close", "volume"])
                w.writerows(rows)
            written.append((p.name, len(rows)))
            print(f"   {p.name}: {len(rows)} bars")
    manifest = {"source": "Open-Meteo archive (open data)", "api": API,
                "sites": [{"name": n, "lat": la, "lon": lo} for n, la, lo in SITES],
                "variables": VARS, "start": START, "end": END,
                "files": [{"file": f, "bars": n} for f, n in written],
                "note": ("The panel is stored WITH THE PROJECT so that the results remain "
                         "reproducible, unlike earlier runs, which wrote "
                         "into the temporary folder of a session."),
                "copyright": "© 2026 Shcherbyna Rostyslav. Data: Open-Meteo, open licence."}
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    print(f"\nseries saved: {len(written)} -> {OUT.relative_to(BASE)}")


if __name__ == "__main__":
    main()
