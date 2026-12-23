# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""Adaptive vs static risk corridor. A STATIC 75% band is miscalibrated across vol regimes
(over-covers calm = wasted budget; under-covers active = blowups). Vol-conditioning (the A1-legal
use of predictable VOLATILITY, not direction) halves the miscalibration. Real, monetizable.
Run: PYTHONPATH=src/python python scripts/research/vol/adaptive_corridor_probe.py"""
import subprocess, numpy as np, warnings
warnings.filterwarnings("ignore"); np.seterr(all="ignore"); SEP="\x1f"
def psql(sql,db):
    r=subprocess.run(["psql","-d",db,"-tAF",SEP,"-c",sql],capture_output=True,text=True)
    return [ln.split(SEP) for ln in r.stdout.splitlines() if ln.strip()]
def clo(s):
    r=psql(f"select close from raw_data.ohlcv_fast where source='binance' and symbol='{s}' and timeframe='1h' order by timestamp desc limit 20000","trading_data"); r.reverse()
    return np.log(np.array([float(v[0]) for v in r]))
def analyze(x, win=24):
    r=np.diff(x); n=len(r); rv=np.full(n,np.nan)
    for i in range(win,n): rv[i]=r[i-win:i].std()
    v=~np.isnan(rv)&(rv>0); r,rv=r[v],rv[v]; n=len(r); cut=n//2
    rtr,rte,rvtr,rvte=r[:cut],r[cut:],rv[:cut],rv[cut:]
    q=np.quantile(np.abs(rtr),0.75); med=np.median(rvtr); calm=rvte<med; act=~calm
    k=np.quantile(np.abs(rtr)/rvtr,0.75)
    return (np.mean(np.abs(rte[calm])<=q), np.mean(np.abs(rte[act])<=q),
            np.mean(np.abs(rte[calm])<=k*rvte[calm]), np.mean(np.abs(rte[act])<=k*rvte[act]))
if __name__=="__main__":
    for s in ["BTCUSDT","ETHUSDT","SOLUSDT"]:
        sc,sa,ac,aa=analyze(clo(s))
        print(f"{s}: static calm/act {sc:.3f}/{sa:.3f} -> adaptive {ac:.3f}/{aa:.3f}")
