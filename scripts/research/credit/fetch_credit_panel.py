#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Download REAL credit data: three independent panels.

PANEL 1, TRADED CREDIT (main). Exchange-traded instruments, OHLC, 2002+: investment grade, high yield, emerging markets, bank
    loans, preferred, convertible, municipal, fallen angels, mortgage. The history covers the real credit stresses: 2008-09
    global crisis, 2011-12 European debt, 2015-16 energy, 2020-03 COVID, 2022 inflation, 2023-03 banks (SVB). Without real
    stresses a check of tail risk is worth nothing.

PANEL 2, PURE CREDIT SPREAD. Return of a credit instrument MINUS the return of treasuries of similar duration. This removes
    interest-rate risk and leaves credit risk, the CSR class of FRTB.

PANEL 3, TRUE OAS BY RATING (ICE BofA through FRED), AAA to CCC. LIMITATION: the anonymous FRED output is cut to about three years
    (2023-08+), so it contains NO major crisis. This panel is confirmatory only.

All sources are public. The panels are kept locally with a manifest and hashes; they are not redistributed with this
repository.

Run: python scripts/research/credit/fetch_credit_panel.py
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import pathlib
import subprocess
import time

BASE = pathlib.Path(__file__).resolve().parents[3]
OUT = BASE / "data" / "research" / "credit"

# -- panel 1: traded credit ---------------------------------------------------
ETF = {
    "LQD":  "investment grade, US corporate (since 2002)",
    "HYG":  "high yield, US corporate",
    "JNK":  "high yield, US corporate, second issuer",
    "EMB":  "emerging-market sovereign debt",
    "PFF":  "preferred shares, subordinated bank credit",
    "MBB":  "agency mortgage-backed securities",
    "CWB":  "convertible bonds",
    "HYD":  "high-yield municipal",
    "VCLT": "long-duration corporate",
    "VCSH": "short-duration corporate",
    "BKLN": "floating-rate bank loans (senior loans)",
    "ANGL": "fallen angels, downgraded from investment grade",
    "SJNK": "short-duration high yield",
    "SHYG": "high yield 0-5 years",
    "EMHY": "emerging-market high yield",
    "IGSB": "investment grade 1-5 years",
}
# treasuries used to subtract interest-rate risk
TSY = {"IEF": "treasuries 7-10 years", "IEI": "treasuries 3-7 years",
       "SHY": "treasuries 1-3 years", "TLT": "treasuries 20+ years"}

# panel 2: (credit instrument, treasury to subtract) by closeness of duration
EXCESS = [("LQD", "IEF"), ("HYG", "IEI"), ("JNK", "IEI"), ("EMB", "IEF"),
          ("VCLT", "TLT"), ("VCSH", "SHY"), ("PFF", "IEF"), ("CWB", "IEI")]

# -- panel 3: true OAS by rating ----------------------------------------------
OAS = {
    "BAMLC0A1CAAA": ("AAA", "US corporate AAA OAS"),
    "BAMLC0A2CAA": ("AA", "US corporate AA OAS"),
    "BAMLC0A3CA": ("A", "US corporate A OAS"),
    "BAMLC0A4CBBB": ("BBB", "US corporate BBB OAS, limit of investment grade"),
    "BAMLH0A1HYBB": ("BB", "US high yield BB OAS"),
    "BAMLH0A2HYB": ("B", "US high yield B OAS"),
    "BAMLH0A3HYC": ("CCC", "US high yield CCC and lower, pre-default segment"),
    "BAMLC0A0CM": ("IG", "US corporate investment grade, index"),
    "BAMLH0A0HYM2": ("HY", "US high yield, index"),
    "BAMLEMCBPIOAS": ("EM", "EM corporate OAS"),
    "BAMLEMHBHYCRPIOAS": ("EMHY", "EM high yield corporate OAS"),
    "BAMLHE00EHYIOAS": ("EUHY", "Euro high yield OAS"),
}

YURL = ("https://query1.finance.yahoo.com/v8/finance/chart/{t}"
        "?period1=0&period2=9999999999&interval=1d")
FURL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"


def curl(url: str) -> str:
    """The network is reached through an external client: a direct python request timed
    out in the original environment, while curl worked.
    """
    return subprocess.run(
        ["curl", "-sS", "--max-time", "90", "-A", "Mozilla/5.0", url],
        capture_output=True, text=True, check=True).stdout


def fetch_yahoo(ticker: str):
    d = json.loads(curl(YURL.format(t=ticker)))
    r = d["chart"]["result"][0]
    ts, q = r["timestamp"], r["indicators"]["quote"][0]
    rows = []
    for i, t in enumerate(ts):
        o, h, lo, c = q["open"][i], q["high"][i], q["low"][i], q["close"][i]
        if None in (o, h, lo, c) or c <= 0:
            continue
        v = q["volume"][i] or 0
        rows.append((dt.date.fromtimestamp(t).isoformat(),
                     round(o, 6), round(h, 6), round(lo, 6), round(c, 6), int(v)))
    return rows


def fetch_fred(sid: str):
    rows = list(csv.reader(io.StringIO(curl(FURL.format(sid=sid)))))
    out = []
    for r in rows[1:]:
        if len(r) < 2:
            continue
        try:
            v = float(r[1])
        except ValueError:                 # FRED writes '.' on holidays
            continue
        if v > 0:
            out.append((r[0], v))
    return out


def write(path: pathlib.Path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> None:
    man = {"fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"), "panels": {}}

    # -- panel 1 --
    print("=== PANEL 1: TRADED CREDIT (Yahoo, OHLC) ===")
    closes: dict[str, dict[str, float]] = {}
    p1 = {}
    for t, desc in {**ETF, **TSY}.items():
        try:
            rows = fetch_yahoo(t)
        except Exception as exc:                                # noqa: BLE001
            print(f"  {t:5s} ERROR: {type(exc).__name__}")
            continue
        if len(rows) < 1200:
            print(f"  {t:5s} too short ({len(rows)})")
            continue
        closes[t] = {r[0]: r[4] for r in rows}
        if t in ETF:                       # treasuries are needed only for subtraction
            h = write(OUT / "etf" / f"{t}.csv",
                      ["date", "open", "high", "low", "close", "volume"], rows)
            p1[t] = {"description": desc, "n": len(rows),
                     "first": rows[0][0], "last": rows[-1][0], "sha256_16": h}
        print(f"  {t:5s} {len(rows):6d} days  {rows[0][0]} .. {rows[-1][0]}")
        time.sleep(1.0)
    man["panels"]["1_traded_credit"] = {
        "source": "Yahoo Finance chart API", "loss_convention":
        "loss = -dlog(close): a fall in the price of a credit instrument is a loss",
        "series": p1}

    # -- panel 2 --
    print("\n=== PANEL 2: PURE CREDIT SPREAD (credit minus treasuries) ===")
    p2 = {}
    for cr, ts in EXCESS:
        if cr not in closes or ts not in closes:
            continue
        common = sorted(set(closes[cr]) & set(closes[ts]))
        if len(common) < 1200:
            continue
        rows = [(d, round(closes[cr][d], 6), round(closes[ts][d], 6))
                for d in common]
        name = f"{cr}_minus_{ts}"
        h = write(OUT / "excess" / f"{name}.csv",
                  ["date", "credit_close", "treasury_close"], rows)
        p2[name] = {"description": f"{ETF[cr]} minus {TSY[ts]}",
                    "n": len(rows), "first": rows[0][0], "last": rows[-1][0],
                    "sha256_16": h}
        print(f"  {name:16s} {len(rows):6d} days  {rows[0][0]} .. {rows[-1][0]}")
    man["panels"]["2_credit_excess"] = {
        "source": "Yahoo Finance, difference of log returns",
        "loss_convention": "loss = -(dlog(credit) - dlog(treasury)): "
                           "interest-rate risk subtracted, credit risk remains (FRTB CSR)",
        "series": p2}

    # -- panel 3 --
    print("\n=== PANEL 3: TRUE OAS BY RATING (ICE BofA / FRED) ===")
    p3 = {}
    for sid, (name, desc) in OAS.items():
        try:
            rows = fetch_fred(sid)
        except Exception as exc:                                # noqa: BLE001
            print(f"  {name:5s} ERROR: {type(exc).__name__}")
            continue
        if len(rows) < 600:
            print(f"  {name:5s} too short ({len(rows)})")
            continue
        h = write(OUT / "oas" / f"{name}.csv", ["date", "close"], rows)
        p3[name] = {"fred_id": sid, "description": desc, "n": len(rows),
                    "first": rows[0][0], "last": rows[-1][0], "sha256_16": h}
        print(f"  {name:5s} {len(rows):6d} days  {rows[0][0]} .. {rows[-1][0]}  "
              f"OAS {min(v for _, v in rows):.2f}..{max(v for _, v in rows):.2f}%")
        time.sleep(1.2)
    man["panels"]["3_true_oas"] = {
        "source": "FRED / ICE BofA option-adjusted spreads",
        "loss_convention": "loss = +dlog(spread): a wider spread is a loss",
        "limitation": "the anonymous FRED output is cut to ~3 years (2023-08+); "
                      "NO major crises, the panel is confirmatory, not the main one",
        "series": p3}

    (OUT / "manifest.json").write_text(
        json.dumps(man, ensure_ascii=False, indent=2), encoding="utf-8")
    tot = sum(len(p["series"]) for p in man["panels"].values())
    print(f"\nseries in total: {tot}")
    print(f"manifest: {OUT / 'manifest.json'}")


if __name__ == "__main__":
    main()
