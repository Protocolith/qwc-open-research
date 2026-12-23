#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Gate F: does L-PRICE predict the real option smile — and can it beat honest rivals?

WHY THE OBVIOUS TEST WOULD HAVE BEEN RIGGED. The registry says "L-PRICE vs SABR/SVI:
out-of-sample replication error". But reading the implementation
(src/python/neozork/qwc_v3/pricing.py) shows L-PRICE has **no free parameter fitted to
option prices at all**: it prices by averaging a payoff over the measured empirical
distribution of the UNDERLYING's own historical returns, martingale-recentred. SVI/SABR,
by contrast, fit 5 parameters directly to the observed smile. Asking "who reproduces
today's smile better" would let SVI interpolate data it has already seen while L-PRICE
predicts from an entirely different data source. SVI would win by construction and the
result would mean nothing.

THE HONEST QUESTION, therefore, is the one L-PRICE actually claims:

    can the measured F of the underlying predict today's market smile,
    against rivals restricted to the SAME information (no peeking at today's option prices)?

Competitors, all blind to today's smile:
  * BS-flat-realized  : Black-Scholes at the underlying's realized vol. This is the
                        Gaussian null — precisely what L-PRICE's BM-limit reduces to,
                        and therefore the claim it must beat to be worth anything.
  * yesterday-smile   : the previous snapshot's smile carried forward, interpolated in
                        log-moneyness. Deliberately the STRONG rival: implied surfaces
                        are highly persistent, and this one is allowed to use real option
                        market information (just one day old).
  * BS-flat-yesterday-ATM : flat vol at yesterday's at-the-money IV — a middle baseline.

PRIOR, RECORDED BEFORE RUNNING (so it cannot be rewritten afterwards):
  L-PRICE is EXPECTED to beat BS-flat-realized (fat tails generate a smile the Gaussian
  cannot), and is EXPECTED TO LOSE to yesterday-smile (that rival sees the option market).
  A win over the Gaussian null alone is a modest, real result; a win over yesterday-smile
  would be a major and frankly surprising one.

Implementation note, stated plainly: the primary pricer here is the direct empirical-measure
formulation V = mean(payoff(S0*exp(r))) over martingale-recentred T-horizon log returns.
That is mathematically the same object as neozork.qwc_v3.pricing.return_measure/call
(where kappa*u IS the log return), implemented directly so the test does not require the
CalibrationSnapshot store. Unconditional on regime — the simplest faithful version.

Usage:
  python3 scripts/research/bench/qwc_lprice_vs_market.py \
    --out docs/proofs/hist/GateF-lprice-vs-market-smile.json
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from collections import defaultdict

import numpy as np
from scipy import stats

SEED = 20260823
LOOKBACK_DAYS = 730          # primary: 2 years of history (practitioner default)
MIN_HISTORY = 400            # need enough bars to build T-horizon samples
MIN_STRIKES = 8              # a smile needs this many strikes to be worth scoring
MAX_T_DAYS = 45              # long-dated smiles are thin; cap the horizon
UNDERLYING_SYMBOL = {"BTC": "BTCUSDT", "ETH": "ETHUSDT",
                     "QQQ": "QQQ", "SPY": "SPY", "TLT": "TLT"}


def psql(sql: str) -> list[list[str]]:
    out = subprocess.run(["psql", "-d", "trading_data", "-tAF", "\t", "-c", sql],
                         capture_output=True, text=True, check=True).stdout
    return [ln.split("\t") for ln in out.strip().split("\n") if ln.strip()]


# ─────────────────────────── Black-Scholes + IV inversion ────────────────────

def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_call(S: float, K: float, sigma: float, T: float) -> float:
    if sigma <= 0 or T <= 0:
        return max(S - K, 0.0)
    v = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + 0.5 * v * v) / v
    return S * _ncdf(d1) - K * _ncdf(d1 - v)


def implied_vol(price: float, S: float, K: float, T: float) -> float | None:
    """Bisection on BS call price -> implied vol. Returns None outside no-arbitrage bounds."""
    intrinsic = max(S - K, 0.0)
    if not np.isfinite(price) or price <= intrinsic + 1e-12 or price >= S:
        return None
    lo, hi = 1e-4, 8.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if bs_call(S, K, mid, T) < price:
            lo = mid
        else:
            hi = mid
    iv = 0.5 * (lo + hi)
    return iv if 1e-3 < iv < 7.9 else None


# ─────────────────────────── the L-PRICE measure ─────────────────────────────

def lprice_smile(logret: np.ndarray, S: float, strikes: np.ndarray, T_days: int) -> dict:
    """Price each strike under the measured empirical F, then invert to implied vol.

    Empirical T-horizon measure: overlapping sums of T daily log-returns, martingale
    recentred so E[exp(r)]=1 (put-call parity holds exactly, as in the reference
    implementation). No parameter is fitted to any option price.
    """
    if len(logret) < T_days + 200:
        return {}
    csum = np.cumsum(logret)
    r = csum[T_days:] - csum[:-T_days]          # overlapping T-day log returns
    m = float(np.mean(np.exp(r)))
    if not np.isfinite(m) or m <= 0:
        return {}
    r = r - math.log(m)
    ST = S * np.exp(r)
    T_years = T_days / 365.0
    out = {}
    for K in strikes:
        price = float(np.mean(np.maximum(ST - K, 0.0)))
        iv = implied_vol(price, S, float(K), T_years)
        if iv is not None:
            out[float(K)] = iv
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate F: L-PRICE vs honest same-information rivals")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lookback", type=int, default=LOOKBACK_DAYS)
    args = ap.parse_args()

    # ---- load option surfaces (calls only; Deribit-style C/P share one IV) ------
    rows = psql("""
        SELECT snapshot_date, ccy, expiry, strike, mark_iv, underlying
        FROM raw_data.options_surface
        WHERE opt_type='C' AND mark_iv > 0 AND underlying > 0
        ORDER BY ccy, snapshot_date, expiry, strike;""")
    smiles: dict[tuple, list] = defaultdict(list)
    for d, ccy, exp, k, iv, u in rows:
        if ccy not in UNDERLYING_SYMBOL:
            continue
        smiles[(ccy, d, exp)].append((float(k), float(iv) / 100.0, float(u)))
    print(f"Smiles loaded (ccy, date, expiry): {len(smiles)}")

    # ---- load underlying daily history -----------------------------------------
    # The stored 1d aggregate for the crypto symbols is stale (ends 2026-07-04) while the
    # option surfaces run to 2026-08-23 — pricing August options off July volatility
    # silently handicapped our own method in the first run of this gate. The 1h series IS
    # current, so daily closes are taken as the LAST 1h close of each day and unioned with
    # the 1d rows; the union is deduplicated keeping the fresher source per date.
    hist: dict[str, list[tuple[str, float]]] = {}
    for ccy, sym in UNDERLYING_SYMBOL.items():
        h = psql(f"""
            WITH d AS (
              SELECT "timestamp"::date AS dt, close, 0 AS src
              FROM raw_data.ohlcv_fast
              WHERE symbol='{sym}' AND timeframe='1d' AND close>0
            ), h AS (
              SELECT DISTINCT ON ("timestamp"::date) "timestamp"::date AS dt, close, 1 AS src
              FROM raw_data.ohlcv_fast
              WHERE symbol='{sym}' AND timeframe='1h' AND close>0
              ORDER BY "timestamp"::date, "timestamp" DESC
            ), u AS (SELECT * FROM d UNION ALL SELECT * FROM h)
            SELECT DISTINCT ON (dt) dt, close FROM u ORDER BY dt, src DESC;""")
        hist[ccy] = [(d, float(c)) for d, c in h]
        print(f"  history {ccy:<4} ({sym}): {len(hist[ccy])} daily bars")

    # ---- Step 1: preregister the smile set + criterion BEFORE any scoring -------
    usable = []
    for (ccy, d, exp), pts in sorted(smiles.items()):
        T = (np.datetime64(exp) - np.datetime64(d)).astype(int)
        if 1 <= T <= MAX_T_DAYS and len(pts) >= MIN_STRIKES and len(hist.get(ccy, [])) >= MIN_HISTORY:
            usable.append({"ccy": ccy, "snapshot_date": d, "expiry": exp,
                            "T_days": int(T), "n_strikes": len(pts)})
    prereg = {
        "seed": SEED, "lookback_days": args.lookback,
        "n_smiles": len(usable),
        "underlyings": sorted({u["ccy"] for u in usable}),
        "hypothesis": "The measured F of the underlying predicts today's market implied-vol "
                      "smile better than rivals restricted to the same information set.",
        "primary_metric": "RMSE in implied vol across the strikes of a smile",
        "win_criterion": "L-PRICE median RMSE lower than BOTH rivals, paired Wilcoxon p<0.05 "
                         "and bootstrap CI of the difference excluding zero.",
        "prior_recorded_before_running": {
            "vs_BS_flat_realized": "expected WIN — this is the Gaussian null L-PRICE must beat",
            "vs_yesterday_smile": "expected LOSS — that rival sees the real option market, "
                                   "just one day stale; implied surfaces are highly persistent",
        },
        "why_not_SVI": "SVI/SABR fit 5 parameters to the very smile being predicted; L-PRICE "
                       "fits nothing to option prices. A same-day replication contest would be "
                       "rigged in SVI's favour and would not test L-PRICE's actual claim.",
        "smiles": usable[:400],
    }
    from pathlib import Path
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    (outp.parent / "gate_f_preregistration.json").write_text(
        json.dumps(prereg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nPreregistration written BEFORE scoring: {len(usable)} smiles, "
          f"{outp.parent / 'gate_f_preregistration.json'}\n")

    # ---- Step 2: score every usable smile ---------------------------------------
    prev_smile: dict[tuple, dict] = {}   # (ccy, expiry) -> {K: iv} of the previous snapshot
    results = []
    started = time.perf_counter()

    for (ccy, d, exp), pts in sorted(smiles.items(), key=lambda x: (x[0][0], x[0][2], x[0][1])):
        T = int((np.datetime64(exp) - np.datetime64(d)).astype(int))
        if not (1 <= T <= MAX_T_DAYS) or len(pts) < MIN_STRIKES:
            continue
        h = hist.get(ccy, [])
        if len(h) < MIN_HISTORY:
            continue

        strikes = np.array([p[0] for p in pts])
        mkt_iv = {p[0]: p[1] for p in pts}
        S = float(np.median([p[2] for p in pts]))

        # causal history: strictly before the snapshot date, then the lookback window
        closes = [c for (dt, c) in h if dt < d]
        if len(closes) < MIN_HISTORY:
            continue
        closes = np.array(closes[-args.lookback:], dtype=float)
        logret = np.diff(np.log(closes))
        if len(logret) < T + 200:
            continue

        # --- model 1: L-PRICE
        lp = lprice_smile(logret, S, strikes, T)
        # --- model 2: BS flat at realized vol over the same window
        rv = float(np.std(logret, ddof=1) * math.sqrt(365.0))
        # --- model 3/4: yesterday's smile, and yesterday's ATM flat
        prev = prev_smile.get((ccy, exp))
        prev_interp = None
        prev_atm = None
        if prev:
            pk = np.array(sorted(prev))
            pv = np.array([prev[k] for k in pk])
            lm_prev = np.log(pk / S)
            lm_now = np.log(strikes / S)
            prev_interp = np.interp(lm_now, lm_prev, pv)
            prev_atm = float(np.interp(0.0, lm_prev, pv))

        common = [k for k in strikes if k in lp and k in mkt_iv]
        if len(common) < MIN_STRIKES:
            prev_smile[(ccy, exp)] = mkt_iv
            continue
        idx = [list(strikes).index(k) for k in common]
        y = np.array([mkt_iv[k] for k in common])
        rec = {"ccy": ccy, "snapshot_date": d, "expiry": exp, "T_days": T,
               "n_strikes_scored": len(common), "spot": S, "realized_vol": round(rv, 4),
               "rmse": {}}
        rec["rmse"]["L-PRICE"] = float(np.sqrt(np.mean((np.array([lp[k] for k in common]) - y) ** 2)))
        rec["rmse"]["BS-flat-realized"] = float(np.sqrt(np.mean((rv - y) ** 2)))
        if prev_interp is not None:
            rec["rmse"]["yesterday-smile"] = float(np.sqrt(np.mean((prev_interp[idx] - y) ** 2)))
            rec["rmse"]["BS-flat-yesterday-ATM"] = float(np.sqrt(np.mean((prev_atm - y) ** 2)))
        results.append(rec)
        prev_smile[(ccy, exp)] = mkt_iv

    print(f"Smiles scored: {len(results)} ({time.perf_counter()-started:.0f}s)")
    if len(results) < 30:
        outp.write_text(json.dumps({"verdict": "INSUFFICIENT-DATA", "n": len(results)},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
        print("Too few: INSUFFICIENT-DATA")
        return

    # ---- Step 3: aggregate + paired tests ---------------------------------------
    models = ["L-PRICE", "BS-flat-realized", "yesterday-smile", "BS-flat-yesterday-ATM"]
    summary = {}
    print(f"\n{'model':<24}{'n':>6}{'median RMSE(IV)':>18}{'mean':>10}")
    for m in models:
        vals = np.array([r["rmse"][m] for r in results if m in r["rmse"]])
        if len(vals) == 0:
            continue
        summary[m] = {"n": int(len(vals)), "median_rmse": round(float(np.median(vals)), 5),
                       "mean_rmse": round(float(np.mean(vals)), 5)}
        print(f"{m:<24}{len(vals):>6}{np.median(vals):>18.4f}{np.mean(vals):>10.4f}")

    rng = np.random.default_rng(SEED)

    def paired(a_name: str, b_name: str) -> dict | None:
        pairs = [(r["rmse"][a_name], r["rmse"][b_name]) for r in results
                 if a_name in r["rmse"] and b_name in r["rmse"]]
        if len(pairs) < 20:
            return None
        g = np.array([x - y for x, y in pairs])      # negative = L-PRICE better (lower RMSE)
        p = float(stats.wilcoxon(g).pvalue)
        boot = np.array([np.mean(rng.choice(g, len(g), replace=True)) for _ in range(4000)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return {"n": len(g), "delta_rmse": round(float(g.mean()), 5),
                "ci95": [round(float(lo), 5), round(float(hi), 5)],
                "p": round(p, 8),
                "lprice_better": bool(g.mean() < 0 and hi < 0 and p < 0.05)}

    comps = {}
    print("\nPaired comparisons (negative delta = L-PRICE more accurate):")
    for rival in ["BS-flat-realized", "yesterday-smile", "BS-flat-yesterday-ATM"]:
        c = paired("L-PRICE", rival)
        if c:
            comps[rival] = c
            verdict = "L-PRICE BETTER" if c["lprice_better"] else (
                "worse" if c["delta_rmse"] > 0 else "not significant")
            print(f"  vs {rival:<24} delta={c['delta_rmse']:+.4f} "
                  f"CI95={c['ci95']} p={c['p']:.3g}  -> {verdict}")

    beats_null = comps.get("BS-flat-realized", {}).get("lprice_better", False)
    beats_strong = comps.get("yesterday-smile", {}).get("lprice_better", False)
    if beats_null and beats_strong:
        verdict = "LPRICE-BEATS-ALL"
        note = ("L-PRICE is more accurate than both the Gaussian null and yesterday's smile. This is a strong "
                "and unexpected result that needs independent rechecking before any claim.")
    elif beats_null:
        verdict = "LPRICE-BEATS-GAUSSIAN-ONLY"
        note = ("L-PRICE is significantly more accurate than the Gaussian null (its own claim, which was "
                "confirmed), but it loses to yesterday's smile: as a stand-alone pricer it does not compete "
                "with the market; its value is the absence of fitting, not accuracy.")
    else:
        verdict = "NO-ADVANTAGE"
        note = ("L-PRICE does not beat even the Gaussian null on these data. The claim about pricing "
                "under the measured F is not confirmed on a real option market.")
    print(f"\nVERDICT Gate F: {verdict}\n  {note}")

    # per-underlying breakdown (descriptive)
    by_ccy = {}
    for ccy in sorted({r["ccy"] for r in results}):
        sub = [r for r in results if r["ccy"] == ccy]
        by_ccy[ccy] = {m: round(float(np.median([r["rmse"][m] for r in sub if m in r["rmse"]])), 5)
                       for m in models if any(m in r["rmse"] for r in sub)}
        by_ccy[ccy]["n_smiles"] = len(sub)
    print("\nBy underlying (median RMSE):")
    for ccy, v in by_ccy.items():
        print(f"  {ccy:<5} n={v['n_smiles']:<4} " +
              "  ".join(f"{m}={v[m]:.3f}" for m in models if m in v))

    payload = {
        "benchmark": "Gate F: L-PRICE vs same-information rivals on the real option smile",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "preregistration": prereg,
        "n_smiles_scored": len(results),
        "summary": summary,
        "comparisons": comps,
        "per_underlying_median_rmse": by_ccy,
        "verdict": verdict,
        "notes": note,
        "per_smile": results,
    }
    outp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {outp}")


if __name__ == "__main__":
    main()
