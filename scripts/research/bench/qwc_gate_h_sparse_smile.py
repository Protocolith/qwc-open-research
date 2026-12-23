#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Gate H: the ONE place in option markets where our proven mechanism should win.

Gate F established one half of a rule: when option quotes are abundant and free,
L-PRICE's distinguishing property — needing no market calibration at all — is worth
nothing, and it loses to simply carrying yesterday's smile forward.

This gate tests the OTHER half. Where quotes are scarce, SVI/SABR have nothing to
calibrate on (five parameters fitted to three or four points), while L-PRICE needs
zero quotes: it prices from the underlying's own history. That is the same mechanism
already proven in Gate B/C/E (works where calibration is impossible), applied to
options. If our advantage is real rather than wishful, it must appear HERE.

Design (a fair fight, deliberately):
  * A full smile is artificially SPARSIFIED to N surviving quotes (N = 3,5,8,12,20,all),
    simulating an illiquid market. IV is then predicted at the HELD-OUT strikes, with
    the wings reported separately — that is where sparsity bites and where our tail
    claim lives.
  * L-PRICE is unaffected by N by construction (it never reads a quote).
  * Rivals are given every reasonable chance:
      - SVI, REGULARISED. An unregularised 5-parameter SVI degenerates at N=3 and
        beating that would be a strawman win. Parameters are constrained and shrunk
        toward a sane prior, as a practitioner would do.
      - quadratic in log-moneyness (3 params) — more stable than SVI at small N.
      - flat at the nearest surviving quote — crude, but often the sanest choice at N=3.
      - yesterday's smile, SPARSIFIED BY THE SAME RULE. If a market is illiquid today
        it was illiquid yesterday; leaving yesterday's smile dense would hand the
        strongest rival an advantage that does not exist in reality.
  * Win criterion, fixed before running: there exists an N* at which L-PRICE is
    significantly better than ALL FOUR rivals, with bootstrap clustered BY EXPIRY
    (options sharing an expiry are not independent observations).

PRIOR, RECORDED BEFORE THE RUN: at the full smile we lose (Gate F already showed that);
at N<=5, especially in the wings, we should win. If we do not win even at N=3, then the
"works without data" property has no value in options either, and that must be stated
plainly rather than explained away.

Usage:
  python3 scripts/research/bench/qwc_gate_h_sparse_smile.py \
    --out docs/proofs/hist/GateH-sparse-smile.json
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
from scipy import optimize, stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwc_lprice_vs_market as gf  # reuse the exact L-PRICE pricer + data loaders

SEED = 20260824
SPARSITY_LEVELS = [3, 5, 8, 12, 20, 0]     # 0 = full smile (Gate F condition)
MIN_STRIKES = 14                            # need enough to hold out meaningfully
MAX_T_DAYS = 45


# ─────────────────────────── rivals ──────────────────────────────────────────

def fit_svi_regularised(k: np.ndarray, w: np.ndarray, T: float) -> callable | None:
    """Raw SVI on total variance w(k)=a+b(rho(k-m)+sqrt((k-m)^2+s^2)), with constraints
    and shrinkage toward a flat prior. Regularisation is what makes this a FAIR rival at
    small N — an unconstrained 5-param fit to 3 points would be a strawman."""
    if len(k) < 3:
        return None
    w0 = float(np.mean(w))
    lam = 1e-3 * max(len(k) <= 5, 0) + 1e-4      # stronger shrinkage when data is scarce

    def resid(p):
        a, b, rho, m, s = p
        model = a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + s * s))
        # shrink b and rho toward 0 (flat smile) so scarce data cannot produce wild wings
        return np.concatenate([model - w, np.sqrt(lam) * np.array([b, rho * b])])

    p0 = [w0, 0.1 * w0 + 1e-6, 0.0, 0.0, 0.1]
    bounds = ([1e-8, 0.0, -0.999, -2.0, 1e-3], [10.0, 10.0, 0.999, 2.0, 5.0])
    try:
        res = optimize.least_squares(resid, p0, bounds=bounds, max_nfev=4000)
    except Exception:
        return None
    a, b, rho, m, s = res.x

    def f(kq: np.ndarray) -> np.ndarray:
        tw = a + b * (rho * (kq - m) + np.sqrt((kq - m) ** 2 + s * s))
        return np.sqrt(np.maximum(tw, 1e-10) / max(T, 1e-9))
    return f


def fit_quadratic(k: np.ndarray, iv: np.ndarray) -> callable | None:
    if len(k) < 3:
        return None
    deg = 2 if len(k) >= 4 else 1
    c = np.polyfit(k, iv, deg)
    return lambda kq: np.clip(np.polyval(c, kq), 1e-3, 8.0)


def fit_flat_nearest(k: np.ndarray, iv: np.ndarray) -> callable:
    return lambda kq: np.array([iv[int(np.argmin(np.abs(k - x)))] for x in np.atleast_1d(kq)])


def sparsify(strikes: np.ndarray, n: int, rng) -> np.ndarray:
    """Indices of the N surviving quotes. Keeps the ATM-most quote plus a spread of
    others — an illiquid book still tends to quote near the money."""
    if n <= 0 or n >= len(strikes):
        return np.arange(len(strikes))
    atm = int(np.argmin(np.abs(strikes - np.median(strikes))))
    keep = {atm}
    pool = [i for i in range(len(strikes)) if i != atm]
    keep.update(rng.choice(pool, size=min(n - 1, len(pool)), replace=False).tolist())
    return np.array(sorted(keep))


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate H: sparse-smile superiority")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lookback", type=int, default=gf.LOOKBACK_DAYS)
    args = ap.parse_args()
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)

    rows = gf.psql("""
        SELECT snapshot_date, ccy, expiry, strike, mark_iv, underlying
        FROM raw_data.options_surface
        WHERE opt_type='C' AND mark_iv > 0 AND underlying > 0
        ORDER BY ccy, snapshot_date, expiry, strike;""")
    smiles: dict[tuple, list] = defaultdict(list)
    for d, ccy, exp, k, iv, u in rows:
        if ccy in gf.UNDERLYING_SYMBOL:
            smiles[(ccy, d, exp)].append((float(k), float(iv) / 100.0, float(u)))

    hist: dict[str, list] = {}
    for ccy, sym in gf.UNDERLYING_SYMBOL.items():
        h = gf.psql(f"""
            WITH d AS (SELECT "timestamp"::date AS dt, close, 0 AS src FROM raw_data.ohlcv_fast
                       WHERE symbol='{sym}' AND timeframe='1d' AND close>0),
                 h AS (SELECT DISTINCT ON ("timestamp"::date) "timestamp"::date AS dt, close, 1 AS src
                       FROM raw_data.ohlcv_fast WHERE symbol='{sym}' AND timeframe='1h' AND close>0
                       ORDER BY "timestamp"::date, "timestamp" DESC),
                 u AS (SELECT * FROM d UNION ALL SELECT * FROM h)
            SELECT DISTINCT ON (dt) dt, close FROM u ORDER BY dt, src DESC;""")
        hist[ccy] = [(d, float(c)) for d, c in h]

    # ---- preregistration BEFORE scoring -----------------------------------------
    usable = []
    for (ccy, d, exp), pts in sorted(smiles.items()):
        T = int((np.datetime64(exp) - np.datetime64(d)).astype(int))
        if 1 <= T <= MAX_T_DAYS and len(pts) >= MIN_STRIKES and len(hist.get(ccy, [])) >= gf.MIN_HISTORY:
            usable.append({"ccy": ccy, "snapshot_date": d, "expiry": exp, "T_days": T,
                            "n_strikes": len(pts)})
    prereg = {
        "seed": SEED, "sparsity_levels": SPARSITY_LEVELS, "n_smiles": len(usable),
        "hypothesis": "Where option quotes are scarce, L-PRICE (which needs none) beats "
                      "smile-fitting models (which need many). This is the untested half of "
                      "the Gate F rule.",
        "win_criterion": "there exists N* at which L-PRICE is significantly better than ALL "
                          "four rivals, bootstrap clustered by expiry",
        "prior_recorded_before_running": {
            "full_smile": "expected LOSS (Gate F already showed this)",
            "N<=5_wings": "expected WIN",
            "if_no_win_at_N=3": "then 'works without data' has no value in options either — "
                                 "must be stated plainly, not explained away",
        },
        "fairness_measures": [
            "SVI is regularised/shrunk so scarce data cannot degenerate it (no strawman)",
            "yesterday's smile is sparsified by the SAME rule (an illiquid market was "
            "illiquid yesterday too)",
            "bootstrap clustered by expiry — options sharing an expiry are not independent",
        ],
        "smiles": usable[:400],
    }
    (outp.parent / "GateH-preregistration.json").write_text(
        json.dumps(prereg, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Preregistration written BEFORE scoring: {len(usable)} smiles\n")

    # ---- scoring -----------------------------------------------------------------
    rng = np.random.default_rng(SEED)
    prev_full: dict[tuple, dict] = {}
    results = []
    t0 = time.perf_counter()

    for (ccy, d, exp), pts in sorted(smiles.items(), key=lambda x: (x[0][0], x[0][2], x[0][1])):
        T = int((np.datetime64(exp) - np.datetime64(d)).astype(int))
        if not (1 <= T <= MAX_T_DAYS) or len(pts) < MIN_STRIKES:
            continue
        h = hist.get(ccy, [])
        closes = [c for (dt, c) in h if dt < d]
        if len(closes) < gf.MIN_HISTORY:
            continue
        closes = np.array(closes[-args.lookback:], dtype=float)
        logret = np.diff(np.log(closes))
        if len(logret) < T + 200:
            continue

        strikes = np.array([p[0] for p in pts])
        mkt = np.array([p[1] for p in pts])
        S = float(np.median([p[2] for p in pts]))
        lm = np.log(strikes / S)
        T_years = T / 365.0
        prev = prev_full.get((ccy, exp))

        lp_map = gf.lprice_smile(logret, S, strikes, T)
        prev_full[(ccy, exp)] = {"strikes": strikes.copy(), "iv": mkt.copy(), "S": S}
        if len(lp_map) < MIN_STRIKES // 2:
            continue

        for N in SPARSITY_LEVELS:
            keep = sparsify(strikes, N, rng)
            held = np.array([i for i in range(len(strikes)) if i not in set(keep.tolist())])
            if len(held) < 4 or len(keep) < 3:
                continue
            kk, ki = lm[keep], mkt[keep]
            w_keep = (ki ** 2) * T_years

            preds = {}
            lp_vals = np.array([lp_map.get(float(strikes[i]), np.nan) for i in held])
            preds["L-PRICE"] = lp_vals

            svi = fit_svi_regularised(kk, w_keep, T_years)
            preds["SVI-regularised"] = svi(lm[held]) if svi else None
            quad = fit_quadratic(kk, ki)
            preds["quadratic"] = quad(lm[held]) if quad else None
            preds["flat-nearest"] = fit_flat_nearest(kk, ki)(lm[held])

            if prev is not None:                       # yesterday, sparsified the SAME way
                pk, pv, pS = prev["strikes"], prev["iv"], prev["S"]
                if len(pk) >= 3:
                    pkeep = sparsify(pk, N, rng)
                    preds["yesterday-sparse"] = np.interp(lm[held], np.log(pk[pkeep] / pS), pv[pkeep])

            y = mkt[held]
            wing = np.abs(lm[held]) > np.median(np.abs(lm[held]))
            rec = {"ccy": ccy, "snapshot_date": d, "expiry": exp, "T_days": T, "N": N,
                   "n_held": int(len(held)), "rmse": {}, "rmse_wings": {}}
            for name, p in preds.items():
                if p is None:
                    continue
                ok = np.isfinite(p) & np.isfinite(y)
                if ok.sum() < 4:
                    continue
                rec["rmse"][name] = float(np.sqrt(np.mean((p[ok] - y[ok]) ** 2)))
                ow = ok & wing
                if ow.sum() >= 2:
                    rec["rmse_wings"][name] = float(np.sqrt(np.mean((p[ow] - y[ow]) ** 2)))
            if "L-PRICE" in rec["rmse"]:
                results.append(rec)

    print(f"Scored (smile x sparsity level): {len(results)}  ({time.perf_counter()-t0:.0f}s)\n")

    RIVALS = ["SVI-regularised", "quadratic", "flat-nearest", "yesterday-sparse"]

    def cluster_boot(sub, metric, rival):
        """Paired bootstrap CLUSTERED BY EXPIRY: options sharing an expiry share one
        market state, so resampling individual smiles would overstate precision."""
        pairs = [(r["expiry"], r[metric]["L-PRICE"] - r[metric][rival])
                 for r in sub if "L-PRICE" in r[metric] and rival in r[metric]]
        if len(pairs) < 15:
            return None
        by_exp = defaultdict(list)
        for e, g in pairs:
            by_exp[e].append(g)
        exps = list(by_exp)
        g_all = np.array([g for _, g in pairs])
        boot = []
        for _ in range(3000):
            pick = rng.choice(len(exps), len(exps), replace=True)
            vals = [v for i in pick for v in by_exp[exps[i]]]
            boot.append(np.mean(vals))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return {"n_smiles": len(pairs), "n_expiry_clusters": len(exps),
                "delta": round(float(g_all.mean()), 5),
                "ci95": [round(float(lo), 5), round(float(hi), 5)],
                "lprice_better": bool(g_all.mean() < 0 and hi < 0)}

    table, best_N = {}, None
    for N in SPARSITY_LEVELS:
        sub = [r for r in results if r["N"] == N]
        if len(sub) < 15:
            continue
        label = "full" if N == 0 else str(N)
        med = {m: round(float(np.median([r["rmse"][m] for r in sub if m in r["rmse"]])), 4)
               for m in ["L-PRICE"] + RIVALS if any(m in r["rmse"] for r in sub)}
        cmp_all = {rv: cluster_boot(sub, "rmse", rv) for rv in RIVALS}
        cmp_wing = {rv: cluster_boot(sub, "rmse_wings", rv) for rv in RIVALS}
        wins_all = [rv for rv, c in cmp_all.items() if c and c["lprice_better"]]
        wins_wing = [rv for rv, c in cmp_wing.items() if c and c["lprice_better"]]
        rivals_present = [rv for rv, c in cmp_all.items() if c]
        beats_all = len(wins_all) == len(rivals_present) and rivals_present
        table[label] = {"n": len(sub), "median_rmse": med,
                        "beats_rivals_overall": wins_all, "beats_rivals_wings": wins_wing,
                        "rivals_compared": rivals_present,
                        "comparisons_overall": cmp_all, "comparisons_wings": cmp_wing}
        if beats_all and best_N is None:
            best_N = label
        print(f"N={label:<7} n={len(sub):<5} " +
              "  ".join(f"{m}={med[m]:.3f}" for m in med) )
        print(f"{'':<12}beats all: {sorted(wins_all)}   in the wings: {sorted(wins_wing)}")

    if best_N:
        verdict = "SPARSE-SMILE-ADVANTAGE-CONFIRMED"
        note = (f"At N*={best_N} quotes L-PRICE is significantly more accurate than ALL rivals. "
                "This is the half of the Gate F rule that had not been tested: "
                "the property 'no calibration data needed' has value exactly where "
                "data are scarce.")
    else:
        any_wing = [lbl for lbl, v in table.items() if v["beats_rivals_wings"]]
        if any_wing:
            verdict = "WINGS-ONLY"
            note = (f"There is no full win at any N. In the wings it wins at N={any_wing}; "
                    "this is weaker than the stated criterion and cannot serve as a claim on its own.")
        else:
            verdict = "NO-SPARSE-ADVANTAGE"
            note = ("Even with three quotes L-PRICE does not beat the smile fitters. "
                    "So the property 'works without data' has no value in options either, "
                    "and this should be stated plainly.")
    print(f"\nVERDICT Gate H: {verdict}\n  {note}")

    payload = {"benchmark": "Gate H: sparse-smile superiority — the untested half of the Gate F rule",
               "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "preregistration": prereg, "n_scored": len(results),
               "by_sparsity": table, "best_N": best_N,
               "verdict": verdict, "notes": note}
    outp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved: {outp}")


if __name__ == "__main__":
    main()
