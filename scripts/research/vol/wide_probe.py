# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""Wide extensions probe: L-DIFF robustness (variance-time vs DFA), regime-conditional
efficiency (lag-1 autocorr calm vs active), and L-SHIFT distribution-drift vs regime change.
Run: PYTHONPATH=src/python python scripts/research/vol/wide_probe.py — see
docs/research/qwc_law_extensions_wide_2026-07-27.md for the write-up."""
import subprocess, numpy as np, warnings
from neozork.qwc_v3.diffusion import diffusion_exponent
from neozork.qwc_v3.shift import distribution_drift
warnings.filterwarnings("ignore"); np.seterr(all="ignore"); SEP="\x1f"
def psql(sql,db):
    r=subprocess.run(["psql","-d",db,"-tAF",SEP,"-c",sql],capture_output=True,text=True)
    return [ln.split(SEP) for ln in r.stdout.splitlines() if ln.strip()]
def clo(s):
    r=psql(f"select close from raw_data.ohlcv_fast where source='binance' and symbol='{s}' and timeframe='1h' order by timestamp desc limit 20000","trading_data"); r.reverse()
    return np.array([float(v[0]) for v in r])
def dfa(x, scales=(8,16,32,64,128,256)):
    y=np.cumsum(x-np.mean(x)); F=[]
    for s in scales:
        if s>=len(y)//4: continue
        nseg=len(y)//s; rms=[np.sqrt(np.mean((y[i*s:(i+1)*s]-np.polyval(np.polyfit(np.arange(s),y[i*s:(i+1)*s],1),np.arange(s)))**2)) for i in range(nseg)]
        F.append((np.log(s),np.log(np.mean(rms))))
    F=np.array(F); return float(np.polyfit(F[:,0],F[:,1],1)[0])
if __name__=="__main__":
    for s in ["BTCUSDT","ETHUSDT","SOLUSDT"]:
        x=np.log(clo(s)); r=np.diff(x)
        print(s, "varH", round(diffusion_exponent(x),3), "DFA-H", round(dfa(r),3))
        idx,dr=distribution_drift(x); print("  L-SHIFT peak z=", round(float((dr.max()-dr.mean())/dr.std()),1))
