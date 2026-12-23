# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""L-PRICE robustness battery — is the F-integral a CORRECT pricer out-of-sample?

For 6 instruments, calibrate F on 70% train, test on disjoint 30%:
  T1 PIT/KS  : apply train F_T CDF to test displacements -> uniform? (WHOLE-distribution
               calibration, the deepest test — not just the corridor).
  T2 VAR-SKILL: variance-swap strike from train F vs REALIZED variance on test, vs a naive
               trailing forecast (RMSE/bias, annualized vol %).
  T3 DIGITAL : L-PRICE P(u>thr) vs BLACK-SCHOLES P vs REALIZED OOS frequency at thr=0,±1,±2
               ATR — where does the non-parametric measure beat the Gaussian (tails)?
  T4 PARITY  : martingale-centered  C - P  vs  (spot - strike)  -> residual ~ 0 (internal
               no-arbitrage consistency).
Everything real, nothing fitted. Failures reported beside successes.
"""
import json
import subprocess
import warnings
import numpy as np

from neozork.qwc_v3 import T_SET, generic_block_readout, measure_calibration
from neozork.qwc_v3 import pricing as P
warnings.filterwarnings("ignore"); np.seterr(all="ignore")
SEP = "\x1f"; BPY = 24 * 365
INSTR = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "ADAUSDT", "AVAXUSDT"]


def psql(sql):
    r = subprocess.run(["psql", "-d", "trading_data", "-tAF", SEP, "-c", sql], capture_output=True, text=True)
    return [ln.split(SEP) for ln in r.stdout.splitlines() if ln.strip()]


def deep(sym, n=20000):
    rows = psql(f"""select open,high,low,close,volume from raw_data.ohlcv_fast
                    where source='binance' and symbol='{sym}' and timeframe='1h'
                    order by timestamp desc limit {n}""")
    rows.reverse()
    return {k: np.array([float(r[i]) for r in rows]) for i, k in enumerate(["open","high","low","close","volume"])}


def snap_and_kappa(a):
    ro = generic_block_readout(a["open"], a["high"], a["low"], a["close"])
    snap = measure_calibration(a["open"], a["volume"], ro, instrument="x", calibrated_at="2026-07-27", t_set=T_SET)
    fin = np.isfinite(ro.atr_c) & (ro.atr_c > 0)
    kappa = float(np.nanmedian(ro.atr_c[fin] / a["open"][:len(ro.atr_c)][fin]))
    return snap, kappa


def ks_uniform(p):
    p = np.sort(p); n = len(p); i = np.arange(1, n + 1)
    return float(np.max(np.abs(np.column_stack([p - (i - 1) / n, i / n - p]))))


def norm_sf(x):
    from math import erf, sqrt
    return 0.5 * (1 - erf(x / sqrt(2)))


RES = {}
print(f"{'instr':<9}{'T':>3} {'KS(train→test PIT)':>18} {'Kvar% (QWC/realzd/naive)':>26} {'parity resid':>13}")
for sym in INSTR:
    a = deep(sym); n = len(a["open"]); cut = int(n * 0.70)
    tr = {k: v[:cut] for k, v in a.items()}; te = {k: v[cut:] for k, v in a.items()}
    s_tr, kap = snap_and_kappa(tr); s_te, _ = snap_and_kappa(te)
    spot = float(te["open"][-1])
    row = {"kappa": round(kap, 5), "per_T": {}}
    # naive trailing variance forecast = variance of train returns over last window as vol
    for T in T_SET:
        try:
            u_tr = np.asarray(s_tr.unprojected(T, 0), float)
            u_te = np.asarray(s_te.unprojected(T, 0), float)
        except Exception:
            continue
        if len(u_tr) < 500 or len(u_te) < 500:
            continue
        # T1 PIT/KS: empirical CDF of train applied to test
        cdf = lambda x: np.searchsorted(np.sort(u_tr), x, side="right") / len(u_tr)
        pit = cdf(u_te); ks = ks_uniform(pit)
        # T2 variance strike (annualized vol %) QWC vs realized(test) vs naive(train std as-is)
        kvar_qwc = P.variance_strike(s_tr, horizon=T, regime=0, kappa=kap, bars_per_year=BPY)
        realT = np.sqrt(np.var(kap * u_te, ddof=1) / T * BPY) * 100
        naive = np.sqrt(np.var(kap * u_tr, ddof=1) / T * BPY) * 100  # train-realized as a naive forecast
        # T3 digital: P(u>thr) L-PRICE vs BS vs realized, at thr in ATR
        sig_tr = float(np.std(u_tr, ddof=1))
        dig = {}
        for thr in (0.0, 1.0, 2.0, -1.0, -2.0):
            lp = float(np.mean(u_tr > thr))
            bs = norm_sf(thr / sig_tr) if sig_tr > 0 else float("nan")
            rz = float(np.mean(u_te > thr))
            dig[str(thr)] = {"lprice": round(lp, 4), "bs": round(bs, 4), "realized": round(rz, 4)}
        # T4 parity at ATM (martingale centered)
        c = P.call(s_tr, horizon=T, regime=0, kappa=kap, spot=spot, strike=spot)
        pu = P.put(s_tr, horizon=T, regime=0, kappa=kap, spot=spot, strike=spot)
        parity = (c - pu) - (spot - spot)      # should be ~0 (forward=spot after centering)
        row["per_T"][T] = {"ks": round(ks, 4), "kvar_qwc": round(kvar_qwc, 1),
                           "realized": round(float(realT), 1), "naive": round(float(naive), 1),
                           "parity_resid_bps": round(parity / spot * 1e4, 2), "digital": dig,
                           "n_tr": len(u_tr), "n_te": len(u_te)}
        if T in (1, 8):
            print(f"{sym:<9}{T:>3} {ks:>18.4f} {f'{kvar_qwc:.1f}/{realT:.1f}/{naive:.1f}':>26} {parity/spot*1e4:>11.2f}bp")
    RES[sym] = row

# ---- aggregate skill: mean |QWC-realized| vs mean |naive-realized| across instr×T ----
qerr = []; nerr = []; ks_all = []
lp_tail = []; bs_tail = []   # |pred-realized| at |thr|=2 (the tails)
for sym, row in RES.items():
    for T, d in row["per_T"].items():
        qerr.append(abs(d["kvar_qwc"] - d["realized"])); nerr.append(abs(d["naive"] - d["realized"]))
        ks_all.append(d["ks"])
        for thr in ("2.0", "-2.0"):
            g = d["digital"][thr]
            lp_tail.append(abs(g["lprice"] - g["realized"])); bs_tail.append(abs(g["bs"] - g["realized"]))
print("\n=== AGGREGATE ROBUSTNESS ===")
print(f"PIT/KS mean={np.mean(ks_all):.4f}  (KS<~0.03 => distribution calibrated OOS)")
print(f"Var-strike MAE: QWC={np.mean(qerr):.1f} vol-pts  vs  naive-trailing={np.mean(nerr):.1f} vol-pts")
print(f"Tail digital MAE (|thr|=2 ATR): L-PRICE={np.mean(lp_tail):.4f}  vs  Black-Scholes={np.mean(bs_tail):.4f}")
print(f"Parity residual: mean |{np.mean([abs(d['parity_resid_bps']) for r in RES.values() for d in r['per_T'].values()]):.2f}| bps (should be ~0)")

open("lost-session-data"
     "6a7ee610-5acf-476f-9927-d526d0b201c0/scratchpad/lprice_results.json", "w").write(json.dumps(RES, indent=1))
print("saved lprice_results.json")
