# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""Probes for L-DISP (basket/correlation via Closure), L-ARB (surface butterfly-convexity
no-arb screen), and L-CONFORMAL (split-conformal on NON-overlapping T-spaced samples so the
distribution-free coverage guarantee is valid). Real data; honest results. See
docs/research/qwc_quantum_economics_2026-07-27.md for the write-up.
Run: PYTHONPATH=src/python python scripts/research/vol/law_extensions_probe.py"""
import subprocess, numpy as np, math, warnings
from collections import defaultdict
from datetime import date
warnings.filterwarnings("ignore"); np.seterr(all="ignore"); SEP = "\x1f"


def psql(sql, db):
    r = subprocess.run(["psql", "-d", db, "-tAF", SEP, "-c", sql], capture_output=True, text=True)
    return [ln.split(SEP) for ln in r.stdout.splitlines() if ln.strip()]


def close(sym):
    r = psql(f"select close from raw_data.ohlcv_fast where source='binance' and symbol='{sym}'"
             f" and timeframe='1h' order by timestamp desc limit 20000", "trading_data")
    r.reverse(); return np.array([float(x[0]) for x in r])


def hurst(x):
    x = np.asarray(x, float); n = len(x); lv = []; lt = []
    for T in [t for t in [1, 2, 3, 5, 8, 13, 21, 34, 55, 89] if t < n // 20]:
        d = x[T:] - x[:-T]
        if len(d) > 100 and np.var(d) > 0:
            lv.append(np.log(np.var(d, ddof=1))); lt.append(np.log(T))
    return np.polyfit(lt, lv, 1)[0] / 2 if len(lt) >= 4 else None


def bs_call(S, K, sig, t):
    if sig <= 0 or t <= 0:
        return max(S - K, 0)
    v = sig * math.sqrt(t); d1 = (math.log(S / K) + .5 * v * v) / v; d2 = d1 - v
    Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
    return S * Phi(d1) - K * Phi(d2)


if __name__ == "__main__":
    b, e = close("BTCUSDT"), close("ETHUSDT"); m = min(len(b), len(e)); b, e = b[-m:], e[-m:]
    rb, re = np.diff(np.log(b)), np.diff(np.log(e)); corr = np.corrcoef(rb, re)[0, 1]
    rbk = np.diff(0.5 * np.log(b) + 0.5 * np.log(e))
    vpred = 0.25 * np.var(rb) + 0.25 * np.var(re) + 0.5 * corr * np.std(rb) * np.std(re)
    print(f"L-DISP: corr(BTC,ETH)={corr:.3f}  basket var meas/pred={np.var(rbk)/vpred:.3f}  spread H={hurst(0.5*np.log(b)-0.5*np.log(e)):.3f}")
    for ccy in ["BTC", "ETH", "SPY", "QQQ"]:
        rows = psql(f"select payload->>'expiry',(payload->>'strike')::float,(payload->>'mark_iv')::float,"
                    f"(payload->>'underlying')::float,payload->>'opt_type' from neozork_base.canonical_observations"
                    f" where family_id='options_surface' and instance_id like 'ccy={ccy}%' and event_time="
                    f"(select max(event_time) from neozork_base.canonical_observations where family_id='options_surface')", "trading_data")
        exp = defaultdict(list)
        for e_, k, iv, und, ot in rows:
            if ot == "C" and iv and float(iv) > 0:
                exp[e_].append((float(k), float(iv), float(und)))
        viol = tot = 0
        for e_, lst in exp.items():
            lst = sorted(set(lst))
            if len(lst) < 3:
                continue
            try:
                tt = max((date.fromisoformat(e_) - date.today()).days, 1) / 365
            except Exception:
                continue
            und = lst[0][2]; pr = [bs_call(und, k, iv / 100, tt) for k, iv, _ in lst]
            for i in range(1, len(pr) - 1):
                tot += 1
                if pr[i - 1] - 2 * pr[i] + pr[i + 1] < -1e-6 * und:
                    viol += 1
        print(f"L-ARB {ccy}: {viol}/{tot} butterfly violations")
    A = 0.25
    for s in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
        x = np.log(close(s))
        for T in (1, 4, 8):
            u = np.abs((x[T:] - x[:-T])[::T]); n = len(u); c = n // 2; cal, te = u[:c], u[c:]
            q = np.quantile(cal, min(math.ceil((len(cal) + 1) * (1 - A)) / len(cal), 1.0))
            print(f"L-CONFORMAL {s} T={T}: cov {np.mean(te<=q):.3f} guar>={1-A-1/(len(cal)+1):.3f}")
