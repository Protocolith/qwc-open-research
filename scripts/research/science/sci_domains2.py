# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""Expansion #2 — the marquee domains the user named: SATELLITES (spacecraft-measured
solar wind, OMNI), TRANSPORTATION (bike-share demand), ENERGY grid (load/wind/solar,
OPSD), HEALTHCARE (gait stride dynamics, PhysioNet). Same honest QWC proof + OOS + floor.
"""
import io
import json
import subprocess
import tempfile
import urllib.request
import warnings
import zipfile
import numpy as np

from neozork.qwc_v3 import T_SET, generic_block_readout, measure_calibration, run_acceptance
from neozork.qwc_v3.laws import corridor_half_width, corridor_coverage

warnings.filterwarnings("ignore"); np.seterr(all="ignore")
SCJSON = ("lost-session-data"
          "6a7ee610-5acf-476f-9927-d526d0b201c0/scratchpad/sci_domains2_results.json")


def getb(url, t=180):
    req = urllib.request.Request(url, headers={"User-Agent": "qwc-science/1.0"})
    return urllib.request.urlopen(req, timeout=t).read()


def get(url, t=120):
    return getb(url, t).decode("utf-8", "replace")


def psql(sql):
    return subprocess.run(["psql", "-d", "qwc_science", "-tAc", sql], capture_output=True, text=True)


def qq(s):
    return "'" + str(s).replace("'", "''") + "'"


def persist(key, title, domain, vals, unit, freq, source, url):
    psql(f"delete from observations where series_key={qq(key)};")
    psql(f"""insert into series(key,title,domain,unit,freq,source,url,n,ingested_at)
             values({qq(key)},{qq(title)},{qq(domain)},{qq(unit)},{qq(freq)},{qq(source)},{qq(url)},{len(vals)},now())
             on conflict(key) do update set n=excluded.n,ingested_at=now(),source=excluded.source,
               url=excluded.url,title=excluded.title,unit=excluded.unit,domain=excluded.domain;""")
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
        for i, v in enumerate(vals):
            f.write(f"{key},{i},{float(v)}\n")
        path = f.name
    r = subprocess.run(["psql", "-d", "qwc_science", "-c",
                        f"\\copy observations(series_key,idx,value) from '{path}' with (format csv)"],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[:200])


def snap_of(name, x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    vol = np.abs(np.diff(x, prepend=x[0])) + 1e-9
    return measure_calibration(x, vol, generic_block_readout(x, x, x, x),
                               instrument=name, calibrated_at="2026-07-23", t_set=T_SET), x


def prove(key):
    r = subprocess.run(["psql", "-d", "qwc_science", "-tAc",
                        f"select value from observations where series_key='{key}' order by idx"],
                       capture_output=True, text=True)
    x = np.array([float(v) for v in r.stdout.split() if v.strip()], float); x = x[np.isfinite(x)]
    out = {"n": int(len(x))}
    if len(x) < 200:
        out["status"] = "too few"; return out
    cut = int(len(x) * 0.70)
    try:
        sf, xf = snap_of(key, x)
        rep = run_acceptance(xf, np.abs(np.diff(xf, prepend=xf[0])) + 1e-9,
                             generic_block_readout(xf, xf, xf, xf), sf)
        out["A1_t"] = round(rep["axioms"]["A1_martingale"]["worst_abs_t"], 2)
    except Exception as e:
        out["status"] = "below floor: " + str(e)[:45]; return out
    try:
        s_tr, _ = snap_of(key + "_tr", x[:cut]); s_te, _ = snap_of(key + "_te", x[cut:])
        out["oos"] = {str(T): round(corridor_coverage(
            s_te, half_width=corridor_half_width(s_tr, horizon=T, regime=0, coverage=0.75),
            horizon=T, regime=0), 3) for T in (1, 3, 8)}
        out["status"] = "OK"
    except Exception as e:
        out["status"] = "OOS below floor: " + str(e)[:40]
    return out


RESULTS = {}


def do(key, title, domain, vals, unit, freq, source, url):
    vals = np.asarray([v for v in vals if v is not None], float); vals = vals[np.isfinite(vals)]
    if len(vals) < 200:
        RESULTS[key] = {"title": title, "domain": domain, "status": "source too short", "n": int(len(vals))}
        print(f"{key:<26} SHORT ({len(vals)})"); return
    persist(key, title, domain, vals, unit, freq, source, url)
    r = prove(key); r["title"] = title; r["domain"] = domain; RESULTS[key] = r
    print(f"{key:<26} n={r['n']:<7} A1|t|={r.get('A1_t')!s:<7} oos={r.get('oos')} [{r['status']}]")


# ---- SATELLITES: OMNI spacecraft-measured solar wind (hourly, 2000-2023) ----
try:
    speed, bmag, dens = [], [], []
    for yr in range(2000, 2024):
        try:
            for ln in get(f"https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/omni2_{yr}.dat").splitlines():
                p = ln.split()
                if len(p) < 30:
                    continue
                b = float(p[8]);  v = float(p[24]);  d = float(p[23])
                if b < 999:  bmag.append(b)
                if v < 9999: speed.append(v)
                if d < 999:  dens.append(d)
        except Exception:
            pass
    do("sat_solar_wind_speed", "Satellite — solar-wind bulk speed (OMNI)", "satellite", speed,
       "km/s", "hourly", "NASA OMNI (ACE/Wind spacecraft) 2000-2023", "https://spdf.gsfc.nasa.gov/pub/data/omni/")
    do("sat_imf_bmag", "Satellite — interplanetary magnetic field |B|", "satellite", bmag,
       "nT", "hourly", "NASA OMNI (ACE/Wind) 2000-2023", "https://spdf.gsfc.nasa.gov/pub/data/omni/")
    do("sat_proton_density", "Satellite — solar-wind proton density", "satellite", dens,
       "n/cc", "hourly", "NASA OMNI (ACE/Wind) 2000-2023", "https://spdf.gsfc.nasa.gov/pub/data/omni/")
except Exception as e:
    print("OMNI ERR", str(e)[:100])

# ---- TRANSPORTATION: bike-share hourly demand ----
try:
    z = zipfile.ZipFile(io.BytesIO(getb("https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip")))
    name = [n for n in z.namelist() if n.endswith("hour.csv")][0]
    import csv as _csv
    rows = list(_csv.DictReader(io.TextIOWrapper(z.open(name), "utf-8")))
    do("transport_bike_demand", "Transportation — bike-share hourly demand", "transport",
       [float(r["cnt"]) for r in rows], "rides/h", "hourly",
       "UCI Bike Sharing (Capital Bikeshare, 2011-2012)", "https://archive.ics.uci.edu/dataset/275")
except Exception as e:
    print("BIKE ERR", str(e)[:100])

# ---- ENERGY grid: OPSD load / wind / solar (Germany, hourly) ----
try:
    raw = get("https://data.open-power-system-data.org/time_series/latest/time_series_60min_singleindex.csv", t=240)
    import csv as _csv
    rd = _csv.reader(io.StringIO(raw))
    hdr = next(rd)
    def col(sub):
        for i, h in enumerate(hdr):
            if sub in h:
                return i
        return None
    ci = {"load": col("DE_load_actual_entsoe_transparency"),
          "wind": col("DE_wind_generation_actual"),
          "solar": col("DE_solar_generation_actual")}
    series = {k: [] for k in ci}
    for row in rd:
        for k, i in ci.items():
            if i is not None and i < len(row) and row[i] not in ("", "NA"):
                try:
                    series[k].append(float(row[i]))
                except ValueError:
                    pass
    do("energy_grid_load", "Energy — electricity load (grid demand)", "energy", series["load"],
       "MW", "hourly", "Open Power System Data, DE load (ENTSO-E)", "https://open-power-system-data.org/")
    do("energy_wind_generation", "Energy — wind power generation", "energy", series["wind"],
       "MW", "hourly", "Open Power System Data, DE wind actual", "https://open-power-system-data.org/")
    do("energy_solar_generation", "Energy — solar power generation", "energy", series["solar"],
       "MW", "hourly", "Open Power System Data, DE solar actual", "https://open-power-system-data.org/")
except Exception as e:
    print("OPSD ERR", str(e)[:120])

# ---- HEALTHCARE: gait stride-interval dynamics (PhysioNet gaitndd) ----
try:
    strides = []
    groups = [("control", 16), ("als", 13), ("park", 15), ("hunt", 20)]
    for pre, cnt in groups:
        for i in range(1, cnt + 1):
            try:
                txt = get(f"https://physionet.org/files/gaitndd/1.0.0/{pre}{i}.ts", t=30)
                for ln in txt.splitlines():
                    p = ln.split()
                    if len(p) >= 2:
                        v = float(p[1])
                        if 0.2 < v < 3.0:  # plausible stride interval (s)
                            strides.append(v)
            except Exception:
                pass
    do("health_gait_stride", "Healthcare — gait stride-interval dynamics", "health", strides,
       "s", "per-stride", "PhysioNet gaitndd (neuro gait, ALS/PD/HD/control)", "https://physionet.org/content/gaitndd/")
except Exception as e:
    print("GAIT ERR", str(e)[:100])

open(SCJSON, "w").write(json.dumps(RESULTS, ensure_ascii=False, indent=1))
ok = sum(1 for r in RESULTS.values() if r.get("status") == "OK")
print(f"\n=== expansion#2: {ok}/{len(RESULTS)} new marquee domains cleared floor ===")
