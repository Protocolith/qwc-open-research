# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""L-DIFF: diffusion-exponent (Hurst via variance-time) discriminator — trading vs non-trading.
Var(U_T) ~ T^(2H). H=0.5 normal diffusion (martingale/efficient); H!=0.5 anomalous (structure).
Real physics (anomalous diffusion), the honest connection to the Wick-rotated Schrodinger propagator."""
import subprocess, numpy as np, warnings
warnings.filterwarnings("ignore"); np.seterr(all="ignore"); SEP="\x1f"
def psql(sql,db):
    r=subprocess.run(["psql","-d",db,"-tAF",SEP,"-c",sql],capture_output=True,text=True)
    return [ln.split(SEP) for ln in r.stdout.splitlines() if ln.strip()]
def hurst(x):
    x=np.asarray(x,float); n=len(x); lv=[]; lt=[]
    for T in [t for t in [1,2,3,5,8,13,21,34,55,89] if t<n//20]:
        d=x[T:]-x[:-T]
        if len(d)>100 and np.var(d)>0: lv.append(np.log(np.var(d,ddof=1))); lt.append(np.log(T))
    return np.polyfit(lt,lv,1)[0]/2.0 if len(lt)>=4 else None
if __name__=="__main__":
    def crypto(s):
        r=psql(f"select close from raw_data.ohlcv_fast where source='binance' and symbol='{s}' and timeframe='1h' order by timestamp desc limit 20000","trading_data"); r.reverse()
        return np.log(np.array([float(x[0]) for x in r]))
    for s in ["BTCUSDT","ETHUSDT","SOLUSDT"]: print(s, round(hurst(crypto(s)),3))
