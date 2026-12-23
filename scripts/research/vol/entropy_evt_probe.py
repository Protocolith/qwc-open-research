# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""L-ENTROPY (entropy-production rate ~ Hurst H for efficient markets) + L-EVT (Hill tail index
alpha; crypto ~2.7 <4 => infinite kurtosis). See docs/research/qwc_law_catalog_blackhole_2026-07-27.md."""
import subprocess, numpy as np
from neozork.qwc_v3.diffusion import diffusion_exponent
from neozork.qwc_v3.entropy import entropy_production_rate, hill_tail_index
SEP="\x1f"
def psql(sql,db):
    r=subprocess.run(["psql","-d",db,"-tAF",SEP,"-c",sql],capture_output=True,text=True)
    return [ln.split(SEP) for ln in r.stdout.splitlines() if ln.strip()]
def clo(s):
    r=psql(f"select close from raw_data.ohlcv_fast where source='binance' and symbol='{s}' and timeframe='1h' order by timestamp desc limit 20000","trading_data"); r.reverse()
    return np.array([float(v[0]) for v in r])
if __name__=="__main__":
    for s in ["BTCUSDT","ETHUSDT","SOLUSDT"]:
        x=np.log(clo(s))
        print(s,"entropy_rate",round(entropy_production_rate(x),3),"H",round(diffusion_exponent(x),3),"tail_alpha",round(hill_tail_index(np.diff(x)),2))
