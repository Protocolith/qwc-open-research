#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Theory battery — give the framework laws a TESTABLE prediction and check it.

These laws are framing (physics/math), not edges. 'Proving fully' = state the claim,
derive a numerically checkable prediction, verify it, honest verdict. BM control always.

  L-SCHR  (Wick-rotation propagator / transition semigroup):
          claim -> increments form a convolution semigroup: phi_T(k) ~= phi_1(k)^T
          test  -> compare empirical char.fn at horizon T to the 1-step CF raised to T.
  L-THERM (entropy production = predictability decay):
          claim -> rate of entropy production tracks the decay of predictive information.
          test  -> entropy_production_rate vs slope of predictive-info decay over lags.
  L-FDT   (fluctuation-dissipation):
          claim -> response after a shock ~ autocorrelation of |r| (linear response).
          test  -> shock-response decay vs ACF(|r|) decay: correlation of the two curves.
  IOM/SM  (coin-theorem boundary): claim -> invariants carry NO directional info.
          test  -> predict sign(next return) from the invariant proxy; AUC ~= 0.5.
"""
from __future__ import annotations
import os, sys, csv, json
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "src", "python"))
from neozork.qwc_v3.entropy import entropy_production_rate      # noqa: E402
RNG = np.random.default_rng(20260728)


def log_returns(path, col="close"):
    rows = list(csv.DictReader(open(path)))
    c = np.array([float(r[col]) for r in rows if r.get(col) not in (None, "", "NaN")])
    c = c[np.isfinite(c) & (c > 0)]
    return np.diff(np.log(c))


def l_schr_semigroup(r, T=4, kmax=150.0, nk=60):
    """phi_T(k) vs phi_1(k)^T. Distance small => convolution-semigroup (propagator) holds."""
    z = (r - r.mean()) / r.std()
    # horizon-T increments (non-overlapping) standardized to same scale (/sqrt(T) if IID)
    m = (len(z) // T) * T
    zT = z[:m].reshape(-1, T).sum(axis=1) / np.sqrt(T)
    ks = np.linspace(-kmax, kmax, nk) * (1.0 / (z.std() + 1e-9))
    phi1 = np.array([np.mean(np.exp(1j * k * z)) for k in ks])
    phiT = np.array([np.mean(np.exp(1j * k * zT)) for k in ks])
    # phi_1(k/sqrt T)^T  (scaling so both describe the sqrt-T-normalized increment)
    ks2 = ks / np.sqrt(T)
    phi1T = np.array([np.mean(np.exp(1j * k * z)) for k in ks2]) ** T
    dist = float(np.max(np.abs(phiT - phi1T)))
    return {"T": T, "max_cf_distance": round(dist, 4),
            "semigroup_holds": bool(dist < 0.10)}


def l_therm(r, lags=(1, 2, 4, 8, 16, 32, 64)):
    """Entropy production vs predictive-info decay of |r| (autocorrelation as info proxy)."""
    epr = entropy_production_rate(r, lags=lags)
    a = np.abs(r) - np.abs(r).mean()
    acf = []
    denom = np.sum(a * a)
    for L in lags:
        acf.append(float(np.sum(a[L:] * a[:-L]) / denom))
    acf = np.array(acf)
    # predictive info ~ -log(1-acf^2)/2 (gaussian MI proxy), decay slope over log-lag
    pinfo = -0.5 * np.log(np.clip(1 - acf ** 2, 1e-9, 1))
    slope = float(np.polyfit(np.log(lags), np.log(np.clip(pinfo, 1e-9, None)), 1)[0])
    return {"entropy_production_rate": (round(float(epr), 4) if epr is not None else None),
            "pinfo_decay_slope": round(slope, 3),
            "pinfo_lag1": round(float(pinfo[0]), 4),
            "link": "decay slope<0 & epr>0 => production accompanies predictability decay"}


def l_fdt(r, maxlag=40, shock_q=0.95):
    """Linear-response check: mean |r| after a big |r| shock vs ACF(|r|). Correlate curves."""
    a = np.abs(r)
    thr = np.quantile(a, shock_q)
    idx = np.where(a[:-maxlag] > thr)[0]
    resp = np.array([a[idx + L].mean() for L in range(1, maxlag + 1)])
    resp = (resp - a.mean()) / a.std()
    ad = a - a.mean()
    denom = np.sum(ad * ad)
    acf = np.array([np.sum(ad[L:] * ad[:-L]) / denom for L in range(1, maxlag + 1)])
    corr = float(np.corrcoef(resp, acf)[0, 1])
    return {"response_acf_corr": round(corr, 3),
            "fdt_like": bool(corr > 0.7),
            "note": "response curve tracks ACF => fluctuation-dissipation-like structure"}


def iom_sm_boundary(r, win=32):
    """Invariant proxy (rolling scale/vol invariant) must NOT predict next-return SIGN. AUC~0.5."""
    a = np.abs(r)
    inv = np.array([a[i - win:i].std() / (a[i - win:i].mean() + 1e-12) for i in range(win, len(r) - 1)])
    y = (r[win + 1:] > 0).astype(int)
    # AUC of inv predicting y (Mann-Whitney)
    order = np.argsort(inv)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(inv) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    auc = float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
    return {"invariant_sign_AUC": round(auc, 4),
            "non_predictive": bool(abs(auc - 0.5) < 0.03),
            "note": "AUC~0.5 => invariant carries no directional info (coin-theorem boundary CONFIRMED)"}


def run(name, r):
    return {"name": name, "n": int(len(r)),
            "L_SCHR": l_schr_semigroup(r), "L_THERM": l_therm(r),
            "L_FDT": l_fdt(r), "IOM_SM": iom_sm_boundary(r)}


def main():
    base = os.path.join(os.path.dirname(__file__), "..", "..", "..")
    res = [run("BTCUSDT_1h", log_returns(os.path.join(base, "specs/calibration/BTCUSDT_1h_calib.csv")))]
    res.append(run("BM_control", RNG.normal(0, 0.005, 19999)))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
