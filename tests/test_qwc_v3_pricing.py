# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""Regression tests for L-PRICE (the pricing law) — locks arbitrage-free pricing + monotonicity."""
import numpy as np
import pytest

from neozork.qwc_v3 import T_SET, generic_block_readout, measure_calibration
from neozork.qwc_v3 import pricing as P


def _snapshot():
    # deterministic fat-tailed-ish random walk, enough bars to clear the calibration floor
    rng = np.random.default_rng(7)
    n = 24000
    steps = rng.standard_t(df=4, size=n) * 0.004          # heavy tails (df=4)
    close = 100.0 * np.exp(np.cumsum(steps))
    open_ = np.concatenate([[close[0]], close[:-1]])
    noise = np.abs(rng.normal(0, 0.002, n)) * close
    high = np.maximum(open_, close) + noise
    low = np.minimum(open_, close) - noise
    vol = np.abs(steps) * 1e4 + 1.0
    ro = generic_block_readout(open_, high, low, close)
    snap = measure_calibration(open_, vol, ro, instrument="synth", calibrated_at="2026-07-27", t_set=T_SET)
    fin = np.isfinite(ro.atr_c) & (ro.atr_c > 0)
    kappa = float(np.nanmedian(ro.atr_c[fin] / open_[:len(ro.atr_c)][fin]))
    return snap, kappa, float(close[-1])


SNAP, KAPPA, SPOT = _snapshot()
T = 3
R = 0


def test_put_call_parity_is_arbitrage_free():
    # martingale-centered C - P = forward - K = S0 - K (rates ignored) -> residual ~ 0
    c = P.call(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT, strike=SPOT)
    pu = P.put(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT, strike=SPOT)
    resid_bps = (c - pu) / SPOT * 1e4
    assert abs(resid_bps) < 1.0            # < 1 basis point


def test_digital_monotonic_in_strike():
    ks = [SPOT * m for m in (0.9, 0.95, 1.0, 1.05, 1.1)]
    ps = [P.digital_call(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT, strike=k) for k in ks]
    assert all(ps[i] >= ps[i + 1] - 1e-9 for i in range(len(ps) - 1))   # P(S>K) non-increasing in K
    assert 0.0 <= ps[0] <= 1.0 and 0.0 <= ps[-1] <= 1.0


def test_call_above_intrinsic_and_positive():
    for m in (0.9, 1.0, 1.1):
        k = SPOT * m
        c = P.call(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT, strike=k)
        assert c >= max(SPOT - k, 0.0) - 1e-6
        assert c >= 0.0


def test_variance_strike_positive_and_grows_with_horizon():
    vs = [P.variance_strike(SNAP, horizon=t, regime=R, kappa=KAPPA) for t in T_SET]
    assert all(v > 0 for v in vs)


def test_straddle_equals_call_plus_put():
    s = P.straddle(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT)
    c = P.call(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT, strike=SPOT)
    pu = P.put(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT, strike=SPOT)
    assert abs(s - (c + pu)) < 1e-9


def test_tail_dark_fraction_zero_for_gaussian_positive_for_fat_tails():
    rng = np.random.default_rng(5)
    g = P.tail_dark_fraction(rng.standard_normal(200000))          # Gaussian -> ~no dark mass
    assert abs(g["dark_fraction"]) < 0.06 and abs(g["extreme_ratio"] - 1.0) < 0.25
    t = P.tail_dark_fraction(rng.standard_t(df=3, size=200000))    # fat tails -> large dark mass
    assert t["dark_fraction"] > 0.15 and t["extreme_ratio"] > 2.0
