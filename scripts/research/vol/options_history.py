# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""Materialize the options-surface ATM implied-vol TERM STRUCTURE per snapshot date into a
compact history table `options_atm_history` — the input for the (still-owed) variance-risk-
premium backtest once enough days accrue. Idempotent (upsert); safe to run daily via launchd.
Source: neozork_base.canonical_observations family=options_surface (accruing since 2026-07-22).
Run: python scripts/research/vol/options_history.py"""
import subprocess
from collections import defaultdict
from datetime import date

SEP = "\x1f"


def psql(sql):
    return subprocess.run(["psql", "-d", "trading_data", "-v", "ON_ERROR_STOP=1", "-c", sql],
                          capture_output=True, text=True)


def rows(sql):
    r = subprocess.run(["psql", "-d", "trading_data", "-tAF", SEP, "-c", sql], capture_output=True, text=True)
    return [ln.split(SEP) for ln in r.stdout.splitlines() if ln.strip()]


psql("""create table if not exists options_atm_history(
  snapshot_date date, ccy text, days_to_expiry int, atm_iv double precision,
  underlying double precision, primary key(snapshot_date, ccy, days_to_expiry));""")

data = rows("""select payload->>'snapshot_date', payload->>'ccy', payload->>'expiry',
                      (payload->>'strike')::float, (payload->>'mark_iv')::float, (payload->>'underlying')::float
               from neozork_base.canonical_observations where family_id='options_surface'""")
# group by (date, ccy, expiry) -> ATM (nearest strike to underlying)
g = defaultdict(list)
for sd, ccy, exp, k, iv, und in data:
    if not iv or float(iv) <= 0:
        continue
    g[(sd, ccy, exp)].append((float(k), float(iv), float(und)))

vals = []
for (sd, ccy, exp), lst in g.items():
    und = lst[0][2]
    atm = min(lst, key=lambda t: abs(t[0] - und))
    try:
        d = (date.fromisoformat(exp) - date.fromisoformat(sd)).days
    except Exception:
        continue
    if d > 0:
        vals.append((sd, ccy, d, round(atm[1], 3), round(und, 2)))

if vals:
    vs = ",".join(f"('{sd}','{ccy}',{d},{iv},{u})" for sd, ccy, d, iv, u in vals)
    psql(f"""insert into options_atm_history(snapshot_date,ccy,days_to_expiry,atm_iv,underlying)
             values {vs} on conflict(snapshot_date,ccy,days_to_expiry)
             do update set atm_iv=excluded.atm_iv, underlying=excluded.underlying;""")

summ = rows("select ccy, count(distinct snapshot_date), min(snapshot_date), max(snapshot_date) from options_atm_history group by ccy order by ccy")
print("options_atm_history now holds:")
for c, n, mn, mx in summ:
    print(f"  {c:<5} {n} days  {mn}..{mx}")
