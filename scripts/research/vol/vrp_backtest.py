# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""Variance-risk-premium mini-backtest on the ALREADY-collected options history: for each
snapshot day, ATM implied (short tenor) vs the realized vol that actually followed (from live
prices). Short-straddle P&L proxy = implied^2 - realized^2. Honest, small-N, indicative.
Run: PYTHONPATH=src/python python scripts/research/vol/vrp_backtest.py"""
import subprocess, numpy as np, datetime as dt
from datetime import date, datetime
from collections import defaultdict
SEP="\x1f"; BPY=24*365
def q(sql):
    r=subprocess.run(["psql","-d","trading_data","-tAF",SEP,"-c",sql],capture_output=True,text=True)
    return [ln.split(SEP) for ln in r.stdout.splitlines() if ln.strip()]
def prices(ccy):
    inst=f"source=binance|symbol={ccy}USDT|timeframe=1h"
    rows=q(f"select event_time,(payload->>'close')::float from neozork_base.canonical_observations "
           f"where family_id='ohlcv_fast' and instance_id='{inst}' order by event_time")
    return [datetime.fromisoformat(r[0]) for r in rows], np.array([float(r[1]) for r in rows])
def rvol(ts,px,d0,days):
    lo=dt.datetime.combine(d0,dt.time(),tzinfo=ts[0].tzinfo); hi=lo+dt.timedelta(days=days)
    idx=[i for i,t in enumerate(ts) if lo<=t<hi]
    if len(idx)<8: return None
    return float(np.std(np.diff(np.log(px[idx])),ddof=1))*np.sqrt(BPY)*100
if __name__=="__main__":
    for ccy in ["BTC","ETH"]:
        ts,px=prices(ccy)
        if len(px)<24: print(ccy,"insufficient prices"); continue
        byd=defaultdict(list)
        for sd,dte,iv in q(f"select snapshot_date,days_to_expiry,atm_iv from options_atm_history where ccy='{ccy}' and days_to_expiry between 2 and 9 order by snapshot_date,days_to_expiry"):
            byd[sd].append((int(dte),float(iv)))
        vrps=[];pnls=[]
        for sd in sorted(byd):
            dte,iv=byd[sd][0]; rv=rvol(ts,px,date.fromisoformat(sd),dte)
            if rv is None: continue
            vrps.append(iv-rv); pnls.append(iv*iv-rv*rv)
        if vrps:
            print(f"{ccy}: N={len(vrps)} meanVRP={np.mean(vrps):+.1f}pp impl>real={sum(v>0 for v in vrps)}/{len(vrps)} shortvolP&L={np.mean(pnls):+.0f}")
