# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""L-INFO (Shannon predictable-information ceiling, bits) + L-MFRAC (MF-DFA multifractal width),
real formulas. Crypto predinfo ~0.036 bits (near-efficient) vs physics ~0.40 (11x); crypto
multifractal ~0.32 vs random walk ~0. See docs/research/qwc_information_multifractal_2026-07-27.md."""
import subprocess, numpy as np
from neozork.qwc_v3.information import predictable_information, multifractal_width
SEP="\x1f"
def psql(sql,db):
    r=subprocess.run(["psql","-d",db,"-tAF",SEP,"-c",sql],capture_output=True,text=True)
    return [ln.split(SEP) for ln in r.stdout.splitlines() if ln.strip()]
def clo(s):
    r=psql(f"select close from raw_data.ohlcv_fast where source='binance' and symbol='{s}' and timeframe='1h' order by timestamp desc limit 20000","trading_data"); r.reverse()
    return np.log(np.array([float(v[0]) for v in r]))
if __name__=="__main__":
    for s in ["BTCUSDT","ETHUSDT","SOLUSDT"]:
        x=clo(s); print(s,"predinfo_bits",round(predictable_information(np.diff(x),1),4),"mfwidth",round(multifractal_width(x),3))
