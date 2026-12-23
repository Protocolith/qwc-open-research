#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Sprint-1 gap-closing battery — promote/deny the practical 'partial' F-laws.

Targets four 🟡-partial laws that directly feed products, plus core robustness:
  L-DISP   volatility clustering / dispersion predictability  -> Ljung-Box on r^2, ACF|r|
  L-SKEW   skewness (with bootstrap CI)                       -> is skew != 0 honestly?
  L-TAIL   tail asymmetry (left vs right)                     -> Hill_L vs Hill_R, ES_L vs ES_R
  L-EVT    tail index alpha robustness                        -> Hill across thresholds (plateau?)
  dark     dark-fraction stability                            -> across q and sub-windows
  F-family which parametric family fits F                     -> Gaussian vs Student-t (cheap)

Every test is run ALSO on a synthetic Gaussian random walk (BM control): an honest
battery must FIRE on real data and stay SILENT on BM. No fitting beyond estimator
windows. Pure numpy (no scipy needed). Every number reproducible.

Usage: ./.venv/bin/python scripts/research/vol/sprint1_gap_battery.py
"""
from __future__ import annotations
import os, sys, csv, math
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src", "python"))
from neozork.qwc_v3.entropy import hill_tail_index          # noqa: E402
from neozork.qwc_v3.pricing import tail_dark_fraction        # noqa: E402

RNG = np.random.default_rng(20260728)


def _chi2_sf(x: float, df: int) -> float:
    if x <= 0:
        return 1.0
    z = ((x / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
    return 0.5 * math.erfc(z / math.sqrt(2))


def log_returns_from_csv(path: str, col: str = "close") -> np.ndarray:
    rows = list(csv.DictReader(open(path)))
    c = np.array([float(r[col]) for r in rows if r.get(col) not in (None, "", "NaN")])
    c = c[np.isfinite(c) & (c > 0)]
    return np.diff(np.log(c))


# ---- individual measurements -------------------------------------------------
def ljung_box(x: np.ndarray, lags=(1, 5, 10, 20)) -> dict:
    x = x - x.mean()
    n = len(x)
    denom = np.sum(x * x)
    out = {}
    for h in lags:
        s = 0.0
        for k in range(1, h + 1):
            rk = np.sum(x[k:] * x[:-k]) / denom
            s += rk * rk / (n - k)
        stat = n * (n + 2) * s
        out[h] = (stat, _chi2_sf(stat, h))
    return out


def skew_kurt(r: np.ndarray) -> tuple[float, float]:
    z = (r - r.mean()) / r.std()
    return float((z ** 3).mean()), float((z ** 4).mean() - 3.0)


def boot_skew_ci(r: np.ndarray, B: int = 2000) -> tuple[float, float, float]:
    n = len(r)
    base = skew_kurt(r)[0]
    vals = np.empty(B)
    for b in range(B):
        s = r[RNG.integers(0, n, n)]
        vals[b] = skew_kurt(s)[0]
    return base, float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def hill_plateau(r: np.ndarray, fracs=(0.02, 0.03, 0.05, 0.07, 0.10)) -> dict:
    return {f: hill_tail_index(r, f) for f in fracs}


def tail_asymmetry(r: np.ndarray, frac: float = 0.05) -> dict:
    right = r[r > 0]
    left = -r[r < 0]
    aR = hill_tail_index(right, frac) if len(right) > 50 else None
    aL = hill_tail_index(left, frac) if len(left) > 50 else None
    qR = float(np.percentile(r, 99))
    qL = float(np.percentile(r, 1))
    return {"alpha_right": aR, "alpha_left": aL, "q99": qR, "q01": qL,
            "asym_ratio": (abs(qL) / qR) if qR else None}


def dark_stability(r: np.ndarray, qs=(0.005, 0.01, 0.02, 0.05), n_sub=5) -> dict:
    across_q = {q: tail_dark_fraction(r, q)["dark_fraction"] for q in qs}
    subs = np.array_split(r, n_sub)
    across_win = [tail_dark_fraction(s, 0.01)["dark_fraction"] for s in subs if len(s) > 500]
    return {"across_q": across_q,
            "sub_window_min": float(min(across_win)) if across_win else None,
            "sub_window_max": float(max(across_win)) if across_win else None}


def which_family(r: np.ndarray) -> dict:
    """Cheap family test: Student-t df from excess kurtosis, compare tail quantile."""
    _, exk = skew_kurt(r)
    df = 6.0 / exk + 4.0 if exk > 0 else float("inf")   # t-family kurtosis relation
    z = (r - r.mean()) / r.std()
    emp_q01 = float(np.percentile(z, 1))
    gauss_q01 = -2.326                                    # N(0,1) 1% quantile
    # standardized t 1% quantile (approx via inverse-CDF-free: scale gaussian by sqrt(df/(df-2)) heuristic upper bound)
    t_tail_heavier = emp_q01 < gauss_q01                  # empirical deeper than gaussian?
    return {"excess_kurtosis": exk, "t_df_est": df,
            "emp_z_q01": emp_q01, "gauss_z_q01": gauss_q01,
            "fatter_than_gaussian": bool(t_tail_heavier),
            "verdict": ("Student-t-like (finite df, fat)" if 2 < df < 30
                        else "near-Gaussian" if df >= 30 else "heavier-than-t")}


def run_series(name: str, r: np.ndarray) -> dict:
    lb_r2 = ljung_box(r * r)
    lb_absr = ljung_box(np.abs(r))
    sk, exk = skew_kurt(r)
    sk_base, sk_lo, sk_hi = boot_skew_ci(r)
    return {
        "name": name, "n": len(r),
        "mean_tstat": float(r.mean() / (r.std() / math.sqrt(len(r)))),
        "L_DISP_LB_r2": {h: (round(v[0], 1), round(v[1], 4)) for h, v in lb_r2.items()},
        "L_DISP_LB_absr": {h: (round(v[0], 1), round(v[1], 4)) for h, v in lb_absr.items()},
        "L_SKEW": {"skew": round(sk_base, 4), "ci95": [round(sk_lo, 4), round(sk_hi, 4)],
                   "sig": not (sk_lo <= 0 <= sk_hi)},
        "L_TAIL": tail_asymmetry(r),
        "L_EVT_alpha": {str(k): (round(v, 3) if v else None) for k, v in hill_plateau(r).items()},
        "dark": dark_stability(r),
        "F_family": which_family(r),
        "excess_kurtosis": round(exk, 2),
    }


def main():
    base = os.path.join(os.path.dirname(__file__), "..", "..", "..")
    datasets = [
        ("BTCUSDT_1h (crypto)", os.path.join(base, "specs/calibration/BTCUSDT_1h_calib.csv"), "close"),
        ("ASN temperature (meteo)", os.path.join(base, "logs/grant_evidence_autocollect/ASN00066062_ohlcv_2015-01-01_2022-12-31_ncei.csv"), "close"),
        ("US-weather TMAX (meteo)", os.path.join(base, "logs/grant_evidence_autocollect/USW00094728_ohlcv_2015-01-01_2022-12-31_ncei.csv"), "close"),
    ]
    results = []
    for label, path, col in datasets:
        if not os.path.exists(path):
            print(f"SKIP (missing): {label}"); continue
        try:
            r = log_returns_from_csv(path, col)
            if len(r) < 800:
                print(f"SKIP (short {len(r)}): {label}"); continue
            results.append(run_series(label, r))
        except Exception as e:  # noqa
            print(f"ERR {label}: {e}")

    # BM control: Gaussian random walk, same length as BTC
    n = results[0]["n"] if results else 19999
    bm = RNG.normal(0, 0.005, n)
    results.append(run_series("BM control (Gaussian RW)", bm))

    import json
    print(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
