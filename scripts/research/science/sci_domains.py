# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""EXPANDED honest cross-domain proof: 20-33 real planetary domains. Each variable is a
distinct physical process. Fetch long auth-free public series -> persist to postgres
qwc_science -> QWC acceptance (A1) + OUT-OF-SAMPLE corridor coverage + sigma_eff^2(T).
The >=5000-in-leg floor is a HONESTY guard; series that miss it are reported, not hidden.
Per-domain persistence: partial progress survives. Idempotent (upsert/replace)."""
import json
import subprocess
import sys
import tempfile
import urllib.request
import warnings
import numpy as np

from neozork.qwc_v3 import T_SET, generic_block_readout, measure_calibration, run_acceptance
from neozork.qwc_v3.laws import corridor_half_width, corridor_coverage

warnings.filterwarnings("ignore"); np.seterr(all="ignore")


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "qwc-science/1.0"})
    return urllib.request.urlopen(req, timeout=120).read().decode("utf-8", "replace")


def psql(sql):
    return subprocess.run(["psql", "-d", "qwc_science", "-tAc", sql], capture_output=True, text=True)


def q(s):
    return "'" + str(s).replace("'", "''") + "'"


def persist(key, title, domain, vals, unit, freq, source, url):
    psql(f"delete from observations where series_key={q(key)};")
    psql(f"""insert into series(key,title,domain,unit,freq,source,url,n,ingested_at)
             values({q(key)},{q(title)},{q(domain)},{q(unit)},{q(freq)},{q(source)},{q(url)},{len(vals)},now())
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
    ro = generic_block_readout(x, x, x, x)
    return measure_calibration(x, vol, ro, instrument=name, calibrated_at="2026-07-23", t_set=T_SET), x


def prove(key):
    r = subprocess.run(["psql", "-d", "qwc_science", "-tAc",
                        f"select value from observations where series_key='{key}' order by idx"],
                       capture_output=True, text=True)
    x = np.array([float(v) for v in r.stdout.split() if v.strip()], float)
    x = x[np.isfinite(x)]
    n = len(x); out = {"n": n}
    if n < 200:
        out["status"] = "too few points"; return out
    cut = int(n * 0.70)
    try:
        sf, xf = snap_of(key, x)
        rep = run_acceptance(xf, np.abs(np.diff(xf, prepend=xf[0])) + 1e-9,
                             generic_block_readout(xf, xf, xf, xf), sf)
        out["A1_t"] = round(rep["axioms"]["A1_martingale"]["worst_abs_t"], 2)
    except Exception as e:
        out["status"] = "below floor: " + str(e)[:45]; return out
    try:
        s_tr, _ = snap_of(key + "_tr", x[:cut]); s_te, _ = snap_of(key + "_te", x[cut:])
        out["oos"] = {}
        for T in (1, 3, 8):
            hw = corridor_half_width(s_tr, horizon=T, regime=0, coverage=0.75)
            out["oos"][str(T)] = round(corridor_coverage(s_te, half_width=hw, horizon=T, regime=0), 3)
        out["status"] = "OK"
    except Exception as e:
        out["status"] = "OOS below floor: " + str(e)[:40]
    return out


# ---------------- LOADERS ----------------
OM = "https://archive-api.open-meteo.com/v1/archive"
OMA = "https://air-quality-api.open-meteo.com/v1/air-quality"
LAT, LON = 52.52, 13.41  # Berlin (single representative site per physical variable)


def open_meteo_weather():
    """One-ish call: many distinct atmospheric/land physical variables, hourly 1980-2024."""
    groups = [
        "temperature_2m,wind_speed_10m,surface_pressure,relative_humidity_2m,cloud_cover",
        "shortwave_radiation,precipitation,soil_temperature_0_to_7cm,soil_moisture_0_to_7cm,dew_point_2m",
    ]
    data = {}
    for g in groups:
        js = json.loads(get(f"{OM}?latitude={LAT}&longitude={LON}&start_date=1980-01-01"
                            f"&end_date=2024-01-01&hourly={g}"))
        data.update(js["hourly"])
    return data


def open_meteo_air():
    js = json.loads(get(f"{OMA}?latitude={LAT}&longitude={LON}&start_date=2013-01-01"
                        f"&end_date=2024-01-01&hourly=pm2_5,pm10,ozone,nitrogen_dioxide,carbon_monoxide"))
    return js["hourly"]


def ndbc_multi():
    """NDBC buoy 41013 historical stdmet: several distinct ocean/atmo variables."""
    cols = {"wave_period_dpd": 9, "sst_wtmp": 14, "sea_pressure": 12, "sea_wind_wspd": 6, "sea_airtemp_atmp": 13}
    acc = {k: [] for k in cols}
    for yr in range(2010, 2024):
        try:
            txt = get(f"https://www.ndbc.noaa.gov/view_text_file.php?filename=41013h{yr}.txt.gz&dir=data/historical/stdmet/")
            for ln in txt.splitlines()[2:]:
                p = ln.split()
                if len(p) < 15:
                    continue
                for k, idx in cols.items():
                    try:
                        v = float(p[idx])
                        if v < 90 and not (k == "sea_pressure" and v < 800):
                            acc[k].append(v)
                    except ValueError:
                        pass
        except Exception:
            pass
    return acc


def usgs_quakes_full():
    mags, depths = [], []
    for yr in range(2010, 2024):
        try:
            gj = json.loads(get("https://earthquake.usgs.gov/fdsnws/event/1/query?format=geojson"
                                f"&starttime={yr}-01-01&endtime={yr}-06-30&minmagnitude=4.5&orderby=time-asc"))
            for f in gj["features"]:
                pr = f["properties"]; co = f["geometry"]["coordinates"]
                if pr.get("mag") is not None:
                    mags.append(pr["mag"])
                if co and co[2] is not None:
                    depths.append(co[2])
        except Exception:
            pass
    return mags, depths


def f107_flux():
    # NOAA SWPC F10.7 daily solar radio flux (long via DSD)
    txt = get("https://services.swpc.noaa.gov/json/f107_cm_flux.json")
    rows = json.loads(txt)
    return [float(r["flux"]) for r in rows if r.get("flux") not in (None, "", -1)]


# ---------------- RUN ----------------
RESULTS = {}


def do(key, title, domain, vals, unit, freq, source, url):
    vals = np.asarray([v for v in vals if v is not None], float)
    vals = vals[np.isfinite(vals)]
    if len(vals) < 200:
        RESULTS[key] = {"title": title, "domain": domain, "status": "source too short", "n": int(len(vals))}
        print(f"{key:<26} SHORT ({len(vals)})"); return
    persist(key, title, domain, vals, unit, freq, source, url)
    r = prove(key); r["title"] = title; r["domain"] = domain
    RESULTS[key] = r
    print(f"{key:<26} n={r['n']:<7} A1|t|={r.get('A1_t')!s:<7} oos={r.get('oos')} [{r['status']}]")


# already-persisted core 4 are re-proved from DB (no refetch)
for key, title, domain in [("solar_sunspots", "Solar — sunspot number", "solar"),
                           ("meteo_temp_berlin", "Meteo — 2m temperature", "meteo"),
                           ("seismo_quake_mag", "Seismo — earthquake magnitude", "seismo"),
                           ("ocean_wave_height", "Ocean — wave height", "ocean")]:
    r = prove(key); r["title"] = title; r["domain"] = domain; RESULTS[key] = r
    print(f"{key:<26} n={r['n']:<7} A1|t|={r.get('A1_t')!s:<7} oos={r.get('oos')} [{r['status']}]")

# Open-Meteo weather (many physical domains)
try:
    w = open_meteo_weather()
    WMAP = {
        "temperature_2m": ("meteo_temp_berlin2", "Meteo — 2m temperature (v)", "meteo", "degC", ),
        "wind_speed_10m": ("atmo_wind_speed", "Atmosphere — 10m wind speed", "atmosphere", "km/h"),
        "surface_pressure": ("atmo_surface_pressure", "Atmosphere — surface pressure", "atmosphere", "hPa"),
        "relative_humidity_2m": ("atmo_humidity", "Atmosphere — relative humidity", "atmosphere", "%"),
        "cloud_cover": ("atmo_cloud_cover", "Atmosphere — cloud cover", "atmosphere", "%"),
        "shortwave_radiation": ("energy_solar_irradiance", "Energy — solar irradiance (PV resource)", "energy", "W/m2"),
        "precipitation": ("hydro_precipitation", "Hydrology — precipitation", "hydro", "mm"),
        "soil_temperature_0_to_7cm": ("agri_soil_temp", "Agriculture — soil temperature", "agriculture", "degC"),
        "soil_moisture_0_to_7cm": ("agri_soil_moisture", "Agriculture — soil moisture", "agriculture", "m3/m3"),
        "dew_point_2m": ("atmo_dewpoint", "Atmosphere — dew point", "atmosphere", "degC"),
    }
    off = 200.0  # shift to keep positive where needed
    for var, (key, title, dom, unit) in WMAP.items():
        if var in w and w[var]:
            arr = [x for x in w[var] if x is not None]
            shift = off if (min(arr) <= 0) else 0.0
            do(key, title, dom, [a + shift for a in arr], unit + ("(+200)" if shift else ""),
               "hourly", "Open-Meteo ERA5 reanalysis, Berlin 1980-2024", OM)
except Exception as e:
    print("open_meteo_weather ERR", str(e)[:80])

# Open-Meteo air quality
try:
    a = open_meteo_air()
    AMAP = {"pm2_5": ("air_pm25", "Air quality — PM2.5", "air"),
            "pm10": ("air_pm10", "Air quality — PM10", "air"),
            "ozone": ("air_ozone", "Air quality — ozone", "air"),
            "nitrogen_dioxide": ("air_no2", "Air quality — NO2", "air"),
            "carbon_monoxide": ("air_co", "Air quality — CO", "air")}
    for var, (key, title, dom) in AMAP.items():
        if var in a and a[var]:
            arr = [x for x in a[var] if x is not None]
            do(key, title, dom, arr, "ug/m3", "hourly", "Open-Meteo CAMS air quality, Berlin 2013-2024", OMA)
except Exception as e:
    print("open_meteo_air ERR", str(e)[:80])

# NDBC multi-variable ocean/atmo
try:
    nd = ndbc_multi()
    NMAP = {"wave_period_dpd": ("Ocean — dominant wave period", "ocean", "s"),
            "sst_wtmp": ("Ocean — sea surface temperature", "ocean", "degC"),
            "sea_pressure": ("Ocean — sea-level pressure", "ocean", "hPa"),
            "sea_wind_wspd": ("Ocean — marine wind speed", "ocean", "m/s"),
            "sea_airtemp_atmp": ("Ocean — marine air temperature", "ocean", "degC")}
    for var, (title, dom, unit) in NMAP.items():
        vals = nd.get(var, [])
        do("ocean_" + var, title, dom, [v + 100 for v in vals], unit + "(+100)", "hourly",
           "NOAA NDBC buoy 41013 2010-2023", "https://www.ndbc.noaa.gov/")
except Exception as e:
    print("ndbc ERR", str(e)[:80])

# USGS seismic derivatives
try:
    mags, depths = usgs_quakes_full()
    do("seismo_quake_depth", "Seismo — earthquake depth", "seismo", depths, "km", "per-event",
       "USGS FDSN global M>=4.5 2010-2023", "https://earthquake.usgs.gov/fdsnws/event/1/")
except Exception as e:
    print("usgs depth ERR", str(e)[:80])

# Solar F10.7
try:
    do("solar_f107", "Solar — F10.7 radio flux", "solar", f107_flux(), "sfu", "daily",
       "NOAA SWPC F10.7 cm flux", "https://services.swpc.noaa.gov/json/f107_cm_flux.json")
except Exception as e:
    print("f107 ERR", str(e)[:80])

open("lost-session-data"
     "6a7ee610-5acf-476f-9927-d526d0b201c0/scratchpad/sci_domains_results.json", "w").write(
    json.dumps(RESULTS, ensure_ascii=False, indent=1))
ok = sum(1 for r in RESULTS.values() if r.get("status") == "OK")
print(f"\n=== {ok}/{len(RESULTS)} domains cleared the honesty floor with full OOS ===")
