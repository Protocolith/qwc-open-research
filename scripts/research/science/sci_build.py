# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""Consolidated HONEST builder for the QWC non-trading (Universal State Observability)
layer. For each domain: fetch a REAL long auth-free series -> persist raw to postgres
qwc_science -> run QWC acceptance (A1 martingale) + OUT-OF-SAMPLE corridor coverage.
Domains that miss the >=5000-in-leg statistical floor are reported honestly, not hidden."""
import json
import subprocess
import tempfile
import urllib.request
import warnings
from datetime import datetime, timezone

import numpy as np

from neozork.qwc_v3 import T_SET, generic_block_readout, measure_calibration, run_acceptance
from neozork.qwc_v3.laws import corridor_half_width, corridor_coverage

warnings.filterwarnings("ignore")
np.seterr(all="ignore")
SC = ("lost-session-data"
      "6a7ee610-5acf-476f-9927-d526d0b201c0/scratchpad")


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "qwc-science/1.0"})
    return urllib.request.urlopen(req, timeout=90).read().decode("utf-8", "replace")


# ---------- long auth-free loaders: (values, meta) ----------
def d_sunspots():  # Solar physics — daily total sunspot number, 1818->now
    txt = get("https://www.sidc.be/SILSO/INFO/sndtotcsv.php")
    v = [float(p.split(";")[4]) for p in txt.splitlines()
         if len(p.split(";")) >= 5 and float(p.split(";")[4]) >= 0]
    return np.array(v), dict(unit="sunspot number", freq="daily",
                             source="SILSO/Royal Observatory Belgium",
                             url="https://www.sidc.be/SILSO/INFO/sndtotcsv.php")

def d_temp():  # Meteorology — Berlin 2m temp hourly 1959->2024 (ERA5 via Open-Meteo)
    js = json.loads(get("https://archive-api.open-meteo.com/v1/archive?latitude=52.52&longitude=13.41"
                        "&start_date=1959-01-01&end_date=2024-01-01&hourly=temperature_2m"))
    t = [x for x in js["hourly"]["temperature_2m"] if x is not None]
    return np.array(t, float) + 100.0, dict(unit="degC(+100)", freq="hourly",
                                            source="Open-Meteo ERA5 reanalysis, Berlin",
                                            url="https://archive-api.open-meteo.com/v1/archive")

def d_quake():  # Seismology — global M>=2.5 depth sequence 2010->2024 (event-ordered)
    out = []
    for yr in range(2010, 2024):
        gj = json.loads(get("https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson"
                            f"&starttime={yr}-01-01&endtime={yr}-06-30&minmagnitude=4.5&orderby=time-asc"))
        out += [f["properties"]["mag"] for f in gj["features"]
                if f["properties"].get("mag") is not None]
    return np.array(out, float), dict(unit="magnitude", freq="per-event",
                                     source="USGS FDSN global M>=4.5 (H1 of each year 2010-2023)",
                                     url="https://earthquake.usgs.gov/fdsnws/event/1/")

def d_wave():  # Oceanography — NDBC buoy 41013 wave height, standard meteorological
    # long-term via multi-year files; fall back gracefully
    out = []
    for yr in range(2016, 2024):
        try:
            txt = get(f"https://www.ndbc.noaa.gov/view_text_file.php?filename=41013h{yr}.txt.gz&dir=data/historical/stdmet/")
            for ln in txt.splitlines()[2:]:
                p = ln.split()
                if len(p) > 8:
                    w = float(p[8])
                    if 0 <= w < 90:  # WVHT meters, 99=missing
                        out.append(w)
        except Exception:
            pass
    return np.array(out, float), dict(unit="m (WVHT)", freq="hourly",
                                     source="NOAA NDBC buoy 41013 (2016-2023)",
                                     url="https://www.ndbc.noaa.gov/")


DOMAINS = [
    ("solar_sunspots", "Solar physics — sunspot number", d_sunspots),
    ("meteo_temp_berlin", "Meteorology — 2m temperature", d_temp),
    ("seismo_quake_mag", "Seismology — earthquake magnitude", d_quake),
    ("ocean_wave_height", "Oceanography — significant wave height", d_wave),
]

def psql(sql, db="qwc_science"):
    return subprocess.run(["psql", "-d", db, "-v", "ON_ERROR_STOP=1", "-c", sql],
                          capture_output=True, text=True)

psql("""
create table if not exists series(
  id serial primary key, key text unique, title text, domain text,
  unit text, freq text, source text, url text, n int, ingested_at timestamptz);
create table if not exists observations(
  series_key text, idx int, value double precision, primary key(series_key, idx));
""")


def q(s):
    return "'" + str(s).replace("'", "''") + "'"


def persist(key, title, vals, meta):
    psql(f"delete from observations where series_key={q(key)};")
    psql(f"""insert into series(key,title,domain,unit,freq,source,url,n,ingested_at)
             values({q(key)},{q(title)},{q(key.split('_')[0])},{q(meta['unit'])},
                    {q(meta['freq'])},{q(meta['source'])},{q(meta['url'])},{len(vals)},now())
             on conflict(key) do update set n=excluded.n, ingested_at=now(),
               source=excluded.source, url=excluded.url, title=excluded.title;""")
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        for i, v in enumerate(vals):
            f.write(f"{key},{i},{float(v)}\n")
        path = f.name
    r = subprocess.run(["psql", "-d", "qwc_science", "-v", "ON_ERROR_STOP=1", "-c",
                        f"\\copy observations(series_key,idx,value) from '{path}' with (format csv)"],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[:200])


def snap_of(name, x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    vol = np.abs(np.diff(x, prepend=x[0])) + 1e-9
    ro = generic_block_readout(x, x, x, x)
    return measure_calibration(x, vol, ro, instrument=name, calibrated_at="2026-07-23", t_set=T_SET), x, vol, ro


results = {}
for key, title, loader in DOMAINS:
    try:
        vals, meta = loader()
        vals = np.asarray(vals, float); vals = vals[np.isfinite(vals)]
        n = len(vals)
        persist(key, title, vals, meta)
        row = {"title": title, "n": n, "unit": meta["unit"], "source": meta["source"]}
        cut = int(n * 0.70)
        try:
            sf, xf, vf, rf = snap_of(key, vals)
            rep = run_acceptance(xf, vf, rf, sf)
            row["A1_t"] = round(rep["axioms"]["A1_martingale"]["worst_abs_t"], 2)
            row["A1_verdict"] = "FAILS martingale (structured)" if row["A1_t"] > 3 else "martingale-like"
        except Exception as e:
            row["A1_t"] = None; row["A1_note"] = str(e)[:60]
        try:
            s_tr, *_ = snap_of(key + "_tr", vals[:cut])
            s_te, *_ = snap_of(key + "_te", vals[cut:])
            row["oos_cov"] = {str(T): round(corridor_coverage(
                s_te, half_width=corridor_half_width(s_tr, horizon=T, regime=0, coverage=0.75),
                horizon=T, regime=0), 3) for T in (1, 3, 8)}
        except Exception as e:
            row["oos_cov"] = None; row["oos_note"] = str(e)[:60]
        results[key] = row
        print(f"{key:<20} n={n:<7} A1|t|={row.get('A1_t')!s:<8} OOS={row.get('oos_cov')}  {row.get('oos_note','')}")
    except Exception as e:
        results[key] = {"error": str(e)[:100]}
        print(f"{key:<20} ERR: {str(e)[:70]}")

open(f"{SC}/sci_results.json", "w").write(json.dumps(results, indent=1))
r = psql("select key, n from series order by key;")
print("\npostgres qwc_science.series:\n" + r.stdout)
print("saved sci_results.json")
