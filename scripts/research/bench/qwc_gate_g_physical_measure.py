#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Gate G: is the measured F better calibrated to REALITY than the Gaussian?

Gate F showed we lose to the market at predicting market PRICES. That is expected and
not a defect: a market price is a risk-neutral (Q) object carrying a risk premium, while
QWC measures the physical (P) distribution. Demanding P == Q is demanding a zero premium.

So the scientific question is the other one: whose distribution better predicts WHAT
ACTUALLY HAPPENED. Every option here has already expired inside the data window, so the
outcome is observed, and each model's stated probability P(S_T > K) can be scored.

Competitors:
  * gaussian-realized : Black-Scholes at the underlying's realized vol — the null the
                        fat-tail claim must beat.
  * hist-sim          : ⚠️ THE MECHANISM CONTROL, and the most important column here.
                        L-PRICE essentially IS an empirical measure; if plain historical
                        simulation scores the same, then QWC's contribution is not in the
                        measure itself, and that has to be said plainly.
  * market-implied    : shown as a REFERENCE COLUMN ONLY. No win is claimed against it,
                        deliberately: over a 7-week calm window with no tail event, any
                        apparent edge over the market reads as "selling vol is profitable",
                        which is precisely the trap this project already paid for
                        (v5-paper-phantom-pnl; vrp_probe.py: "earns small and often,
                        loses big and at once").

Statistics: options sharing one expiry share ONE outcome. ~40k options are NOT 40k
independent observations — they are ~195 events. All bootstraps are CLUSTERED BY EXPIRY
and the effective n is reported as the cluster count, not the option count.

Usage:
  python3 scripts/research/bench/qwc_gate_g_physical_measure.py \
    --out docs/proofs/hist/GateG-physical-measure.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwc_lprice_vs_market as gf

SEED = 20260824
MAX_T_DAYS = 45
LOOKBACK = gf.LOOKBACK_DAYS


def _ncdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, float) / math.sqrt(2.0)))


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate G: physical-measure calibration against reality")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    outp = Path(args.out); outp.parent.mkdir(parents=True, exist_ok=True)

    rows = gf.psql("""
        SELECT snapshot_date, ccy, expiry, strike, mark_iv, underlying
        FROM raw_data.options_surface
        WHERE opt_type='C' AND mark_iv>0 AND underlying>0
        ORDER BY ccy, snapshot_date, expiry, strike;""")
    smiles = defaultdict(list)
    for d, ccy, exp, k, iv, u in rows:
        if ccy in gf.UNDERLYING_SYMBOL:
            smiles[(ccy, d, exp)].append((float(k), float(iv) / 100.0, float(u)))

    hist = {}
    for ccy, sym in gf.UNDERLYING_SYMBOL.items():
        h = gf.psql(f"""
            WITH d AS (SELECT "timestamp"::date AS dt, close, 0 AS src FROM raw_data.ohlcv_fast
                       WHERE symbol='{sym}' AND timeframe='1d' AND close>0),
                 h AS (SELECT DISTINCT ON ("timestamp"::date) "timestamp"::date AS dt, close, 1 AS src
                       FROM raw_data.ohlcv_fast WHERE symbol='{sym}' AND timeframe='1h' AND close>0
                       ORDER BY "timestamp"::date, "timestamp" DESC),
                 u AS (SELECT * FROM d UNION ALL SELECT * FROM h)
            SELECT DISTINCT ON (dt) dt, close FROM u ORDER BY dt, src DESC;""")
        hist[ccy] = {d: float(c) for d, c in h}
        print(f"  history {ccy:<4}: {len(hist[ccy])} days, up to {max(hist[ccy]) if hist[ccy] else '—'}")

    prereg = {"seed": SEED,
              "hypothesis": "The measured F predicts realised outcomes better than the Gaussian.",
              "primary_metric": "Brier score on the binary outcome S_T > K",
              "mechanism_control": "hist-sim — if it matches QWC, the contribution is not the measure",
              "market_column_is_reference_only": True,
              "clustering": "bootstrap clustered by expiry date; effective n = number of expiries",
              "prior": {"vs_gaussian": "expected WIN, strongest in the tails",
                         "vs_hist_sim": "expected PARITY — this is the honest control",
                         "vs_market": "not claimed either way; calm 7-week window cannot see the tail"}}
    (outp.parent / "GateG-preregistration.json").write_text(
        json.dumps(prereg, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nPreregistration written BEFORE scoring\n")

    recs = []
    t0 = time.perf_counter()
    for (ccy, d, exp), pts in sorted(smiles.items()):
        T = int((np.datetime64(exp) - np.datetime64(d)).astype(int))
        if not (1 <= T <= MAX_T_DAYS):
            continue
        H = hist.get(ccy, {})
        S_T = H.get(exp)                       # realised underlying at expiry
        if S_T is None:                        # expiry not observable yet -> skip
            continue
        closes = [c for dt, c in sorted(H.items()) if dt < d]
        if len(closes) < gf.MIN_HISTORY:
            continue
        arr = np.array(closes[-LOOKBACK:], float)
        lr = np.diff(np.log(arr))
        if len(lr) < T + 200:
            continue

        strikes = np.array([p[0] for p in pts])
        mkt_iv = np.array([p[1] for p in pts])
        S0 = float(np.median([p[2] for p in pts]))
        Ty = T / 365.0

        # QWC / L-PRICE physical measure (martingale-recentred, as the reference impl)
        cs = np.cumsum(lr)
        r = cs[T:] - cs[:-T]
        m = float(np.mean(np.exp(r)))
        r_q = r - math.log(m) if m > 0 else r
        ST_q = S0 * np.exp(r_q)

        # mechanism control: plain historical simulation, NO martingale recentring
        ST_h = S0 * np.exp(r)

        rv = float(np.std(lr, ddof=1) * math.sqrt(365.0))
        outcome = (S_T > strikes).astype(float)

        p_qwc = np.array([np.mean(ST_q > k) for k in strikes])
        p_hist = np.array([np.mean(ST_h > k) for k in strikes])
        with np.errstate(divide="ignore", invalid="ignore"):
            d2 = (np.log(S0 / strikes) - 0.5 * rv * rv * Ty) / (rv * math.sqrt(Ty) + 1e-12)
            p_gauss = _ncdf(d2)
            d2m = (np.log(S0 / strikes) - 0.5 * mkt_iv ** 2 * Ty) / (mkt_iv * math.sqrt(Ty) + 1e-12)
            p_mkt = _ncdf(d2m)

        lm = np.log(strikes / S0)
        for i in range(len(strikes)):
            recs.append({"ccy": ccy, "expiry": exp, "snapshot_date": d, "T": T,
                          "log_moneyness": float(lm[i]), "outcome": float(outcome[i]),
                          "p": {"QWC-Fmeasure": float(p_qwc[i]), "hist-sim": float(p_hist[i]),
                                 "gaussian-realized": float(p_gauss[i]),
                                 "market-implied": float(p_mkt[i])}})

    print(f"Options with an observed outcome: {len(recs)}  ({time.perf_counter()-t0:.0f}s)")
    if len(recs) < 500:
        outp.write_text(json.dumps({"verdict": "INSUFFICIENT-DATA", "n": len(recs)},
                                    ensure_ascii=False, indent=2), encoding="utf-8")
        print("Too few: INSUFFICIENT-DATA"); return

    expiries = sorted({r["expiry"] for r in recs})
    print(f"Independent events (expiries): {len(expiries)}  <- effective n, NOT {len(recs)}\n")

    MODELS = ["QWC-Fmeasure", "hist-sim", "gaussian-realized", "market-implied"]
    y = np.array([r["outcome"] for r in recs])
    brier = {m: float(np.mean((np.array([r["p"][m] for r in recs]) - y) ** 2)) for m in MODELS}
    print(f"{'model':<22}{'Brier (lower is better)':>20}")
    for m in MODELS:
        print(f"{m:<22}{brier[m]:>20.5f}")

    rng = np.random.default_rng(SEED)
    by_exp = defaultdict(list)
    for i, r in enumerate(recs):
        by_exp[r["expiry"]].append(i)

    def cluster_cmp(a, b, subset=None):
        idx_all = subset if subset is not None else list(range(len(recs)))
        sel = set(idx_all)
        ga = np.array([(recs[i]["p"][a] - recs[i]["outcome"]) ** 2 for i in idx_all])
        gb = np.array([(recs[i]["p"][b] - recs[i]["outcome"]) ** 2 for i in idx_all])
        diff = ga - gb
        groups = [[j for j, i in enumerate(idx_all) if recs[i]["expiry"] == e]
                  for e in expiries]
        groups = [g for g in groups if g]
        boot = []
        for _ in range(3000):
            pick = rng.choice(len(groups), len(groups), replace=True)
            vals = [diff[j] for gi in pick for j in groups[gi]]
            boot.append(np.mean(vals))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return {"delta_brier": round(float(diff.mean()), 6),
                "ci95": [round(float(lo), 6), round(float(hi), 6)],
                "n_options": len(idx_all), "n_expiry_clusters": len(groups),
                "qwc_better": bool(diff.mean() < 0 and hi < 0)}

    print("\nComparisons (negative delta = QWC better), clustered by expiry:")
    comps = {}
    for rival in ["gaussian-realized", "hist-sim", "market-implied"]:
        c = cluster_cmp("QWC-Fmeasure", rival)
        comps[rival] = c
        tag = "QWC BETTER" if c["qwc_better"] else ("worse" if c["delta_brier"] > 0 else "not significant")
        extra = "  [FOR REFERENCE, no win is claimed]" if rival == "market-implied" else ""
        print(f"  vs {rival:<20} Δ={c['delta_brier']:+.5f} CI95={c['ci95']} -> {tag}{extra}")

    # tails: where the fat-tail claim actually lives
    tail_idx = [i for i, r in enumerate(recs) if abs(r["log_moneyness"]) > 0.10]
    tails = {}
    if len(tail_idx) > 200:
        print(f"\nTAILS (|log-moneyness|>0.10, n={len(tail_idx)}):")
        for rival in ["gaussian-realized", "hist-sim"]:
            c = cluster_cmp("QWC-Fmeasure", rival, tail_idx)
            tails[rival] = c
            tag = "QWC BETTER" if c["qwc_better"] else ("worse" if c["delta_brier"] > 0 else "not significant")
            print(f"  vs {rival:<20} Δ={c['delta_brier']:+.5f} CI95={c['ci95']} -> {tag}")

    beats_gauss = comps["gaussian-realized"]["qwc_better"]
    same_as_hist = not comps["hist-sim"]["qwc_better"] and comps["hist-sim"]["delta_brier"] >= -1e-4
    if beats_gauss and not same_as_hist:
        verdict = "F-MEASURE-BETTER-CALIBRATED"
        note = ("The measured F is calibrated to reality better than the Gaussian null AND better than plain "
                "historical simulation, so the contribution is in the measure and not in using history.")
    elif beats_gauss:
        verdict = "BEATS-GAUSSIAN-BUT-EQUALS-HISTSIM"
        note = ("F beats the Gaussian null but does NOT differ from ordinary historical simulation. "
                "Honest conclusion: the value here is in dropping the Gaussian assumption, not in anything "
                "specific to our method; any quant can run a historical simulation.")
    else:
        verdict = "NO-CALIBRATION-ADVANTAGE"
        note = "The measured F is not calibrated to reality better than the Gaussian null on these data."
    print(f"\nVERDICT Gate G: {verdict}\n  {note}")

    payload = {"benchmark": "Gate G: physical-measure calibration against realised outcomes",
               "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "preregistration": prereg,
               "n_options": len(recs), "n_expiry_clusters": len(expiries),
               "effective_n_note": "expiry clusters are the independent unit, not options",
               "brier": brier, "comparisons": comps, "tails": tails,
               "verdict": verdict, "notes": note}
    outp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {outp}")


if __name__ == "__main__":
    main()
