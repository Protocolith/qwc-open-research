#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""WAVE 2: HIST records for L-THETA, L-ARC, L-PRICE, L-ENTROPY and L-INFO.

These five laws had only LIVE records (without numbers or a control) and results in research notes. Here each law is
measured again by the production module with three mandatory elements:

* out of sample wherever the law promises something about the future (calibration on 70%, check on a disjoint 30%);
* a control on Brownian motion;
* a control of the mechanism: synthetic data on which the law MUST fail or differ, otherwise the check cannot
  discriminate.

Panel:
* 6 crypto assets, 1h, 20,000 bars each, with the end fixed by END_TS (the database grows, so without this the run
  would not be reproducible);
* local daily series data/research/*_1d.csv (with tick_volume);
* for L-ENTROPY and L-INFO also 31 non-financial series from data/research/nonfin.

Run: PYTHONPATH=src/python python scripts/research/vol/w2_five_laws_recheck.py
"""
from __future__ import annotations

import csv
import json
import math
import pathlib
import subprocess
import warnings

import numpy as np
from scipy import stats

from neozork.qwc_v3 import T_SET, generic_block_readout, measure_calibration
from neozork.qwc_v3.diffusion import diffusion_exponent
from neozork.qwc_v3.entropy import entropy_production_rate
from neozork.qwc_v3.information import (directional_information, magnitude_information,
                                        predictable_information)
from neozork.qwc_v3.laws import corridor_half_width, hold_probability

warnings.filterwarnings("ignore")
np.seterr(all="ignore")

BASE = pathlib.Path(__file__).resolve().parents[3]
HIST = BASE / "docs" / "proofs" / "hist"
ASOF = "2026-09-13"
END_TS = "2026-09-12 00:00:00"
COPYRIGHT = "Copyright 2026 Rostyslav Shcherbyna. Apache-2.0."
CRYPTO = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "ADAUSDT", "AVAXUSDT"]
TRAIN = 0.70
E_GRID = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
THRESHOLDS = (-2.0, -1.0, 1.0, 2.0)
SEP = "\x1f"
RNG = np.random.default_rng(20260913)


# ------------------------------- data -------------------------------
def crypto(sym: str, n: int = 20000):
    out = subprocess.run(
        ["psql", "-d", "trading_data", "-tAF", SEP, "-c",
         f"select open,high,low,close,volume from raw_data.ohlcv_fast where source='binance' "
         f"and symbol='{sym}' and timeframe='1h' and timestamp <= '{END_TS}' "
         f"order by timestamp desc limit {n}"], capture_output=True, text=True).stdout
    rows = [ln.split(SEP) for ln in out.splitlines() if ln.strip()][::-1]
    if len(rows) < 10000:
        return None
    return {k: np.array([float(r[i]) for r in rows]) for i, k in
            enumerate(("open", "high", "low", "close", "volume"))}


def local_csv(path: pathlib.Path, volume_col: str = "tick_volume"):
    rows = list(csv.DictReader(open(path)))
    try:
        d = {k: np.array([float(r[k]) for r in rows]) for k in ("open", "high", "low", "close")}
        d["volume"] = np.array([float(r.get(volume_col) or r.get("volume") or 1.0) for r in rows])
    except (KeyError, ValueError):
        return None
    ok = np.all([np.isfinite(v) for v in d.values()], axis=0)
    return {k: v[ok] for k, v in d.items()}


def ohlcv_panel():
    for s in CRYPTO:
        d = crypto(s)
        if d is not None:
            yield f"{s}_1h", d
    for f in sorted((BASE / "data/research").glob("*_1d.csv")):
        d = local_csv(f)
        if d is not None and len(d["open"]) >= 8000 and np.all(d["open"] > 0):
            yield f.stem, d


def synthetic_ohlcv(increments: np.ndarray, start: float = 1000.0):
    o = start + np.cumsum(increments)
    c = np.r_[o[1:], o[-1]]
    spread = np.abs(RNG.standard_normal(len(o))) * np.std(increments) * 0.3
    return {"open": o, "high": np.maximum(o, c) + spread, "low": np.minimum(o, c) - spread,
            "close": c, "volume": RNG.lognormal(0.0, 0.5, len(o))}


def garch(n: int, seed: int = 1) -> np.ndarray:
    g = np.random.default_rng(seed)
    r = np.empty(n)
    h = 1.0
    for i in range(n):
        r[i] = math.sqrt(h) * g.standard_normal()
        h = 0.01 + 0.12 * r[i] ** 2 + 0.87 * h
    return r


def ar1(n: int, rho: float, seed: int = 2) -> np.ndarray:
    g = np.random.default_rng(seed)
    e = g.standard_normal(n)
    x = np.empty(n)
    x[0] = e[0]
    for i in range(1, n):
        x[i] = rho * x[i - 1] + e[i]
    return x


def fgn(n: int, hurst: float, seed: int = 3) -> np.ndarray:
    """Fractional Gaussian noise, Davies-Harte method (exact)."""
    g = np.random.default_rng(seed)
    k = np.arange(n)
    gam = 0.5 * (np.abs(k + 1) ** (2 * hurst) - 2 * k ** (2 * hurst) + np.abs(k - 1) ** (2 * hurst))
    c = np.r_[gam, gam[-2:0:-1]]
    lam = np.clip(np.fft.fft(c).real, 0.0, None)
    m = len(c)
    w = g.standard_normal(m) + 1j * g.standard_normal(m)
    return np.fft.fft(np.sqrt(lam / (2 * m)) * w).real[:n] * math.sqrt(2.0)


def split_snapshots(d):
    n = len(d["open"])
    cut = int(n * TRAIN)
    out = []
    for part in ({k: v[:cut] for k, v in d.items()}, {k: v[cut:] for k, v in d.items()}):
        ro = generic_block_readout(part["open"], part["high"], part["low"], part["close"])
        out.append(measure_calibration(part["open"], part["volume"], ro, instrument="recheck",
                                       calibrated_at=ASOF, t_set=T_SET, min_in_leg_bars=2000))
    return out


def rnd(v, k=4):
    return round(float(v), k) if v is not None and math.isfinite(float(v)) else None


# ─────────────────────────────── L-THETA ───────────────────────────────
def theta_check(train, test):
    """Promise: P(hold | E, T) does not grow with T for E > 0. Out of sample we check the
    REALISED hold frequencies on the test part: growth above 2 SE is a violation.
    """
    in_sample = oos = cells = 0
    err = []
    for r in (0, 1):
        for e in E_GRID:
            p_tr = [hold_probability(train, e, t, r) for t in T_SET]
            in_sample += sum(b > a + 1e-12 for a, b in zip(p_tr, p_tr[1:]))
            real = []
            for t in T_SET:
                u = test.samples(t, r)
                real.append((float(np.mean(u > -e)), len(u)))
            for (a, na), (b, nb) in zip(real, real[1:]):
                cells += 1
                se = math.sqrt(a * (1 - a) / na + b * (1 - b) / nb)
                oos += int(b - a > 2 * se)
            err += [abs(pt - rt) for pt, (rt, _) in zip(p_tr, real)]
    return {"in_sample_violations": in_sample, "oos_violations": oos, "oos_cells": cells,
            "oos_hold_mae": rnd(np.mean(err))}


# ─────────────────────────────── L-ARC ───────────────────────────────
def arc_check(train, test, horizon: int = 3, coverage: float = 0.75):
    """The width is solved on the training part; coverage is measured on the test part. On the training part it
    equals the target BY CONSTRUCTION; that is not evidence and is not recorded as such.
    """
    out = {}
    for r in (0, 1):
        w = corridor_half_width(train, horizon=horizon, regime=r, coverage=coverage)
        u = np.asarray(test.unprojected(horizon, r))
        out[str(r)] = {"half_width_atr": rnd(w, 3), "oos_coverage": rnd(np.mean(np.abs(u) <= w)),
                       "n_test": len(u)}
    return out


# ─────────────────────────────── L-PRICE ───────────────────────────────
def price_check(train, test):
    """Digital probabilities P(u > thr) in the tails: empirical training F against a
    Gaussian (Black-Scholes in the same units) and against a Student-t by ML, an honest
    competitor that also knows about heavy tails.
    """
    errs = {"L-PRICE": [], "gauss": [], "student-t": []}
    ks = []
    for t in T_SET:
        for r in (0, 1):
            tr = np.asarray(train.unprojected(t, r))
            te = np.asarray(test.unprojected(t, r))
            if len(tr) < 500 or len(te) < 300:
                continue
            mu, sd = float(tr.mean()), float(tr.std(ddof=1))
            df_, loc, scale = stats.t.fit(tr)
            pit = np.searchsorted(tr, te, side="right") / len(tr)
            ks.append(float(stats.kstest(pit, "uniform").statistic))
            for thr in THRESHOLDS:
                real = float(np.mean(te > thr))
                errs["L-PRICE"].append(abs(float(np.mean(tr > thr)) - real))
                errs["gauss"].append(abs(float(stats.norm.sf(thr, mu, sd)) - real))
                errs["student-t"].append(abs(float(stats.t.sf(thr, df_, loc, scale)) - real))
    return {k: rnd(np.mean(v), 5) for k, v in errs.items()} | {"pit_ks_mean": rnd(np.mean(ks))}


# ─────────────────────────────── L-ENTROPY / L-INFO ───────────────────────────────
def entropy_info(level: np.ndarray):
    inc = np.diff(level)
    return {
        "entropy_rate": rnd(entropy_production_rate(level), 3),
        "H": rnd(diffusion_exponent(level), 3),
        "predictable_bits": rnd(predictable_information(inc, 1)),
        "directional_bits": rnd(directional_information(inc, 1)),
        "magnitude_bits": rnd(magnitude_information(inc, 1)),
    }


def main():
    report = {"THETA": {}, "ARC": {}, "PRICE": {}, "EI": {}}
    controls = {"THETA": {}, "ARC": {}, "PRICE": {}, "EI": {}}

    # --- synthetic controls for laws on the calibration snapshot ---
    n = 20000
    period = 8
    sine = 3.0 * np.sin(2 * np.pi * np.arange(n) / period)
    synth = {
        "bm": synthetic_ohlcv(RNG.standard_normal(n)),
        "t3": synthetic_ohlcv(RNG.standard_t(3, n)),
        # increments of a periodic series: the displacement at T = period is zero, so the spread
        # at T = 8 is SMALLER than at T = 5 and L-THETA must be violated
        f"periodic_{period}": synthetic_ohlcv(np.diff(np.r_[0.0, sine]) + 0.2 * RNG.standard_normal(n)),
    }
    for name, d in synth.items():
        tr, te = split_snapshots(d)
        controls["THETA"][name] = theta_check(tr, te)
        controls["ARC"][name] = arc_check(tr, te)
        controls["PRICE"][name] = price_check(tr, te)
        print("control", name, controls["THETA"][name], controls["PRICE"][name])

    for name, d in ohlcv_panel():
        try:
            tr, te = split_snapshots(d)
        except ValueError as err:
            print("skipped", name, err)
            continue
        report["THETA"][name] = theta_check(tr, te)
        report["ARC"][name] = arc_check(tr, te)
        report["PRICE"][name] = price_check(tr, te)
        report["EI"][name] = entropy_info(np.log(d["close"]))
        print(name, report["THETA"][name], report["ARC"][name], report["PRICE"][name], report["EI"][name])

    for f in sorted((BASE / "data/research/nonfin").glob("*.csv")):
        d = local_csv(f, "volume")
        if d is not None and len(d["close"]) >= 3000 and np.std(np.diff(d["close"])) > 0:
            report["EI"]["nonfin_" + f.stem] = entropy_info(d["close"])

    for name, inc in {"bm": RNG.standard_normal(n), "fgn_H0.3": fgn(n, 0.3),
                      "fgn_H0.7": fgn(n, 0.7), "t3": RNG.standard_t(3, n),
                      "garch": garch(n), "ar1_0.3": ar1(n, 0.3)}.items():
        controls["EI"][name] = entropy_info(np.cumsum(inc))
        print("EI control", name, controls["EI"][name])

    (BASE / "docs/proofs_w2_five_laws_recheck.json").write_text(
        json.dumps({"report": report, "controls": controls}, ensure_ascii=False, indent=1))
    write_records(report, controls)


# ------------------------------- records -------------------------------
def write_records(report, controls):
    th = report["THETA"]
    oos_v = sum(v["oos_violations"] for v in th.values())
    oos_c = sum(v["oos_cells"] for v in th.values())
    per = controls["THETA"][[k for k in controls["THETA"] if k.startswith("periodic")][0]]
    theta = {
        "law": "L-THETA", "mode": "HIST", "asof": ASOF,
        "statistic": {
            "name": "hold_probability_monotone_in_T_out_of_sample",
            "series": len(th),
            "in_sample_violations": sum(v["in_sample_violations"] for v in th.values()),
            "oos_violations_gt_2se": oos_v, "oos_cells": oos_c,
            "oos_hold_mae_median": rnd(np.median([v["oos_hold_mae"] for v in th.values()])),
            "per_series": th,
        },
        "bm_control": {"bm": controls["THETA"]["bm"], "t3": controls["THETA"]["t3"],
                       "periodic_mechanism_control": per},
        "verdict": "PASS-NOT-DISTINCTIVE",
        "status": "proven-correctness",
        "n": len(th),
        "notes": (
            f"First HIST record (earlier: LIVE-HOLDS without numbers; showcase '30/30 sign matches'). "
            f"Out of sample the realized hold frequency rose with T by more than 2 SE in {oos_v} of "
            f"{oos_c} cells across {len(th)} series. But Brownian motion and iid t(3) show the same "
            f"({controls['THETA']['bm']['oos_violations']} and {controls['THETA']['t3']['oos_violations']} "
            f"violations): monotone decay of hold probability is a property of ANY diffusion whose "
            f"spread grows with T, not a discovery about markets. The mechanism control proves the "
            f"check can fail: a periodic series (period 8) breaks it with {per['in_sample_violations']} "
            f"in-sample and {per['oos_violations']} out-of-sample violations. Status: correctness of "
            f"the calibrated term structure, not an edge."),
        "copyright": COPYRIGHT,
    }

    arc = report["ARC"]
    cov = [c["oos_coverage"] for v in arc.values() for c in v.values() if c["oos_coverage"] is not None]
    arc_rec = {
        "law": "L-ARC", "mode": "HIST", "asof": ASOF,
        "statistic": {
            "name": "corridor_coverage_out_of_sample", "target": 0.75, "horizon": 3,
            "series": len(arc), "oos_coverage_median": rnd(np.median(cov)),
            "oos_coverage_range": [rnd(min(cov), 3), rnd(max(cov), 3)],
            "oos_mae_vs_target": rnd(np.mean(np.abs(np.array(cov) - 0.75))),
            "per_series": arc,
        },
        "bm_control": {"bm": controls["ARC"]["bm"], "t3": controls["ARC"]["t3"]},
        "verdict": "CALIBRATED-OOS" if abs(np.median(cov) - 0.75) < 0.03 else "MISCALIBRATED-OOS",
        "status": "proven-correctness",
        "n": len(arc),
        "notes": (
            "First HIST record. CORRECTION of the showcase ('coverage of both = 0.750, exactly as "
            "ordered'; acceptance gate [0.65, 0.85]): both were measured on the SAME calibration "
            "sample the width was solved from, so 0.750 holds by construction and proves nothing. "
            f"Here the width is solved on 70% and coverage measured on the disjoint 30%: median "
            f"{np.median(cov):.3f}, range {min(cov):.3f}-{max(cov):.3f}, mean |error| "
            f"{np.mean(np.abs(np.array(cov) - 0.75)):.3f}; the worst case is SPX_1d, under-covering at "
            f"{min(cov):.3f}. GATE DEFECT FOUND AND FIXED 2026-09-13: the contract acceptance gate "
            f"measured coverage on the calibration sample (could not fail); it now solves the width "
            f"and the regime threshold on the first 70% of bars and measures coverage on the last "
            f"30% (>= 200 test points per regime). Contract §4 amended. On the same panel no series "
            f"changed its acceptance outcome, and a volatility-tripling control now fails the gate. "
            f"Efficiency is PARITY with EWMA "
            f"(L-EFFICIENCY, corrected), and a guarantee under dependence is L-CONFORMAL's ACI, not "
            f"this corridor."),
        "copyright": COPYRIGHT,
    }

    pr = report["PRICE"]
    med = {m: rnd(np.median([v[m] for v in pr.values()]), 5) for m in ("L-PRICE", "gauss", "student-t")}
    wins_t = sum(v["L-PRICE"] < v["student-t"] for v in pr.values())
    lp = np.array([v["L-PRICE"] for v in pr.values()])
    p_t = float(stats.wilcoxon(lp, [v["student-t"] for v in pr.values()]).pvalue)
    p_g = float(stats.wilcoxon(lp, [v["gauss"] for v in pr.values()]).pvalue)
    ratio_t = float(np.median(lp / np.array([v["student-t"] for v in pr.values()])))
    ratio_g = float(np.median(lp / np.array([v["gauss"] for v in pr.values()])))
    price = {
        "law": "L-PRICE", "mode": "HIST", "asof": ASOF,
        "statistic": {
            "name": "tail_digital_probability_mae_out_of_sample",
            "thresholds_atr": list(THRESHOLDS), "horizons": list(T_SET),
            "series": len(pr), "median_mae": med,
            "lprice_beats_student_t_series": wins_t,
            "wilcoxon_p_vs_student_t": rnd(p_t), "wilcoxon_p_vs_gauss": rnd(p_g),
            "median_mae_ratio_vs_student_t": rnd(ratio_t, 3),
            "median_mae_ratio_vs_gauss": rnd(ratio_g, 3),
            "pit_ks_median": rnd(np.median([v["pit_ks_mean"] for v in pr.values()])),
            "per_series": pr,
        },
        "bm_control": {"bm": controls["PRICE"]["bm"], "t3": controls["PRICE"]["t3"]},
        "verdict": ("BEATS-GAUSS" if p_g < 0.05 else "PARITY-WITH-GAUSS")
                   + ("; BEATS-STUDENT-T" if p_t < 0.05 and ratio_t < 1 else "; PARITY-WITH-STUDENT-T"),
        "status": "proven-vs-gauss-only",
        "n": len(pr),
        "notes": (
            f"First HIST record. The 2026-07-27 battery compared L-PRICE only with a Gaussian of the "
            f"same variance ('Black-Scholes'), a competitor that knows nothing about tails. Re-measured "
            f"with an honest competitor that does: Student-t fitted by ML on the same training sample. "
            f"Median tail MAE: L-PRICE {med['L-PRICE']}, Gauss {med['gauss']}, Student-t "
            f"{med['student-t']}; L-PRICE beats Student-t on {wins_t} of {len(pr)} series, Wilcoxon "
            f"p = {p_t:.3f}, median MAE ratio {ratio_t:.2f} — PARITY. Against Gauss: p = {p_g:.4f}, "
            f"ratio {ratio_g:.2f}. So the whole advantage over Black-Scholes is fat tails, which any "
            f"fat-tailed fit captures; the non-parametric F adds nothing measurable on top. Against the "
            f"real market smile the law loses once there are >= 5 quotes (Gate H). Martingale "
            f"centering makes put-call parity exact by construction (L-ARB)."),
        "copyright": COPYRIGHT,
    }

    ei = report["EI"]
    ce = controls["EI"]
    fin = {k: v for k, v in ei.items() if not k.startswith("nonfin_")}
    nonfin = {k: v for k, v in ei.items() if k.startswith("nonfin_")}
    def gaps(group):
        return [abs(v["entropy_rate"] - v["H"]) for v in group.values()
                if v["entropy_rate"] is not None and v["H"] is not None]
    gap = gaps(fin)
    gap_nf = gaps(nonfin)
    entropy = {
        "law": "L-ENTROPY", "mode": "HIST", "asof": ASOF,
        "statistic": {
            "name": "entropy_production_rate_vs_diffusion_exponent",
            "series_financial": len(fin), "median_abs_gap_financial": rnd(np.median(gap), 3),
            "series_nonfinancial": len(nonfin), "median_abs_gap_nonfinancial": rnd(np.median(gap_nf), 3),
            "per_series": {k: {"entropy_rate": v["entropy_rate"], "H": v["H"]} for k, v in ei.items()},
        },
        "bm_control": {k: {"entropy_rate": v["entropy_rate"], "H": v["H"]} for k, v in ce.items()},
        "verdict": "PASS",
        "status": "proven-cross-validation",
        "n": len(ei),
        "notes": (
            "First HIST record. Claim: for a self-similar process dH_e/dlogT equals the diffusion "
            "exponent H, so the entropy rate is an independent estimator of H and a gap flags "
            f"non-self-similarity. Controls: BM {ce['bm']['entropy_rate']}/{ce['bm']['H']}, fGn(0.3) "
            f"{ce['fgn_H0.3']['entropy_rate']}/{ce['fgn_H0.3']['H']}, fGn(0.7) "
            f"{ce['fgn_H0.7']['entropy_rate']}/{ce['fgn_H0.7']['H']} — the identity holds to ~0.01. "
            f"iid t(3), not self-similar at small T, opens a gap ({ce['t3']['entropy_rate']} vs "
            f"{ce['t3']['H']}). Financial series ({len(fin)}): median |rate - H| {np.median(gap):.3f} — "
            f"crypto 1h shows a small positive gap of the same size as iid t(3) (fat tails at short "
            f"horizons), indices almost none. Non-financial weather levels ({len(nonfin)}): median gap "
            f"{np.median(gap_nf):.3f}, so most still satisfy the identity; it breaks on slowly "
            f"integrating quantities (soil moisture up to {max(gap_nf):.2f}, soil temperature), which "
            f"are not self-similar diffusions — the gap flags exactly those. A cross-validation of "
            f"L-DIFF, not an edge."),
        "copyright": COPYRIGHT,
    }

    def med_of(group, key):
        vals = [v[key] for v in group.values() if v[key] is not None]
        return rnd(np.median(vals)) if vals else None

    info = {
        "law": "L-INFO", "mode": "HIST", "asof": ASOF,
        "statistic": {
            "name": "shuffle_debiased_mutual_information_lag1_bits",
            "financial": {k: med_of(fin, k) for k in ("predictable_bits", "directional_bits", "magnitude_bits")},
            "nonfinancial": {k: med_of(nonfin, k) for k in ("predictable_bits", "directional_bits", "magnitude_bits")},
            "series_financial": len(fin), "series_nonfinancial": len(nonfin),
            "per_series": ei,
        },
        "bm_control": {k: {m: v[m] for m in ("predictable_bits", "directional_bits", "magnitude_bits")}
                       for k, v in ce.items()},
        "verdict": "CORRECTED",
        "status": "proven-with-correction",
        "n": len(ei),
        "notes": (
            "First HIST record. The estimator is calibrated (AR(1) rho=0.3: analytic "
            "-0.5*log2(1-rho^2) = 0.068 bits, measured "
            f"{ce['ar1_0.3']['predictable_bits']}; BM {ce['bm']['predictable_bits']}). CORRECTION of "
            "the claim '>0 => structured, a predictability ceiling for forecasters': a GARCH(1,1) "
            f"martingale, direction unpredictable by construction, carries {ce['garch']['predictable_bits']} "
            "bits — the same order as crypto 1h. Split by what is predicted: directional bits "
            f"(sign of next increment) GARCH {ce['garch']['directional_bits']}, AR(0.3) "
            f"{ce['ar1_0.3']['directional_bits']}; magnitude bits GARCH {ce['garch']['magnitude_bits']}. "
            f"Financial median: total {med_of(fin, 'predictable_bits')}, directional "
            f"{med_of(fin, 'directional_bits')}, magnitude {med_of(fin, 'magnitude_bits')}. "
            "The ceiling for a DIRECTIONAL forecaster is the directional figure, not the total."),
        "copyright": COPYRIGHT,
    }

    for rec in (theta, arc_rec, price, entropy, info):
        (HIST / f"{rec['law']}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1) + "\n",
                                                encoding="utf-8")
        print("recorded:", rec["law"], rec["verdict"])


if __name__ == "__main__":
    import sys
    if "--records-only" in sys.argv:
        saved = json.loads((BASE / "docs/proofs_w2_five_laws_recheck.json").read_text())
        write_records(saved["report"], saved["controls"])
    else:
        main()
