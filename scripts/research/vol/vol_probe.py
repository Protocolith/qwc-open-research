# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""THE MARTINGALE DIVIDEND — cheap math-before-backtest probe.

A1 says DIRECTION is a martingale (E[U_T]=0) — unpredictable. But a martingale constrains
only the FIRST moment; the SECOND moment (variance) is measured by F and IS forecastable.
A delta-neutral variance/straddle position is therefore A1-LEGAL. Test whether QWC's
measured-F volatility forecast is (a) calibrated vs realized, and (b) different from the
option-implied volatility surface (a tradeable, direction-free edge).

Compares three annualized vol term-structures for BTC & ETH:
  QWC(F)  — from the frozen measured distribution (no options, no fitting)
  IMPLIED — ATM implied vol per expiry from the live options surface (the market's price)
  REALIZED— trailing realized vol from OHLCV (the ground truth so far)
"""
import json
import subprocess
import warnings
from datetime import date
import numpy as np

from neozork.qwc_v3 import T_SET, generic_block_readout, measure_calibration
warnings.filterwarnings("ignore"); np.seterr(all="ignore")
SEP = "\x1f"
BARS_PER_YEAR = 24 * 365


def psql(sql, db="trading_data"):
    r = subprocess.run(["psql", "-d", db, "-tAF", SEP, "-c", sql], capture_output=True, text=True)
    return [ln.split(SEP) for ln in r.stdout.splitlines() if ln.strip()]


def deep_ohlc(sym, n=20000):
    rows = psql(f"""select open,high,low,close,volume from raw_data.ohlcv_fast
                    where source='binance' and symbol='{sym}' and timeframe='1h'
                    order by timestamp desc limit {n}""")
    rows.reverse()
    a = {k: np.array([float(r[i]) for r in rows]) for i, k in enumerate(["open","high","low","close","volume"])}
    return a


def atm_iv_term(ccy):
    """ATM implied-vol term structure from the live options surface (nearest strike to spot)."""
    rows = psql(f"""select payload->>'expiry', (payload->>'strike')::float,
                           (payload->>'mark_iv')::float, (payload->>'underlying')::float,
                           payload->>'snapshot_date'
                    from neozork_base.canonical_observations
                    where family_id='options_surface' and instance_id like 'ccy={ccy}%'
                      and event_time=(select max(event_time) from neozork_base.canonical_observations
                                      where family_id='options_surface')""")
    by_exp = {}
    for exp, strike, iv, und, snap in rows:
        if not iv or float(iv) <= 0:
            continue
        by_exp.setdefault(exp, []).append((float(strike), float(iv), float(und), snap))
    out = []
    for exp, lst in by_exp.items():
        und = lst[0][2]; snap = lst[0][3]
        atm = min(lst, key=lambda t: abs(t[0] - und))  # nearest strike to spot
        try:
            d = (date.fromisoformat(exp) - date.fromisoformat(snap)).days
        except Exception:
            continue
        if d > 0:
            out.append((d, atm[1]))  # (days to expiry, ATM IV %)
    return sorted(out)


def realized_vol(close, window_bars):
    r = np.diff(np.log(close))
    if len(r) < window_bars:
        window_bars = len(r)
    return float(np.std(r[-window_bars:], ddof=1)) * np.sqrt(BARS_PER_YEAR) * 100  # annualized %


def qwc_vol(a):
    """QWC structural vol from the frozen measured F: sigma of 1-bar normalized displacement
    (in ATR units) x measured ATR/price -> per-bar return sigma -> annualized. Zero fitting."""
    ro = generic_block_readout(a["open"], a["high"], a["low"], a["close"])
    snap = measure_calibration(a["open"], a["volume"], ro, instrument="btc",
                               calibrated_at="2026-07-27", t_set=T_SET)
    atr_over_p = np.nanmedian(ro.atr_c[np.isfinite(ro.atr_c)] /
                              a["open"][:len(ro.atr_c)][np.isfinite(ro.atr_c)])
    # regime-blended 1-bar displacement sigma (ATR units) -> return units
    sig_atr = 0.5 * (snap.sigma_by_regime[0] + snap.sigma_by_regime[1])
    per_bar = sig_atr * atr_over_p
    ann = per_bar * np.sqrt(BARS_PER_YEAR) * 100
    # term-structure via sigma_eff^2(T): vol(T) annualized from Var(U_T)
    ts = {}
    for T in T_SET:
        s = snap.samples(T, 0)
        if len(s) > 2:
            se = np.sqrt(np.var(s, ddof=1) / T) * atr_over_p * np.sqrt(BARS_PER_YEAR) * 100
            ts[T] = round(float(se), 1)
    return round(float(ann), 1), ts, round(float(atr_over_p * 100), 3)


for sym, ccy in [("BTCUSDT", "BTC"), ("ETHUSDT", "ETH")]:
    print(f"\n================  {ccy}  ================")
    a = deep_ohlc(sym)
    qv, qts, atrp = qwc_vol(a)
    print(f"QWC structural vol (from frozen F, annualized): {qv}%   [1-bar ATR/price={atrp}%]")
    print(f"QWC vol term-structure by horizon T (bars): {qts}")
    for w, lbl in [(24*7,"7d"),(24*30,"30d"),(24*90,"90d")]:
        print(f"REALIZED vol trailing {lbl:>4}: {realized_vol(a['close'], w):.1f}%")
    iv = atm_iv_term(ccy)
    if iv:
        print("IMPLIED ATM vol term-structure (days -> IV%):")
        for d, v in iv[:10]:
            print(f"   {d:>4}d : {v:.1f}%")
        # variance risk premium proxy: nearest implied vs 30d realized
        near = iv[0][1]; rv30 = realized_vol(a['close'], 24*30)
        print(f">>> IMPLIED(near {iv[0][0]}d)={near:.1f}%  vs  REALIZED(30d)={rv30:.1f}%  "
              f"vs  QWC={qv:.1f}%   | implied-realized premium = {near-rv30:+.1f} pts")
    else:
        print("IMPLIED: no options snapshot parsed")
