# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""See the module under test for the definition."""
import numpy as np
import pytest

from neozork.qwc_v3 import T_SET, generic_block_readout, measure_calibration
from neozork.qwc_v3 import pricing as P


def _snapshot(df: float = 4.0, seed: int = 7):
    rng = np.random.default_rng(seed)
    n = 24000
    steps = rng.standard_t(df=df, size=n) * 0.004
    close = 100.0 * np.exp(np.cumsum(steps))
    open_ = np.concatenate([[close[0]], close[:-1]])
    noise = np.abs(rng.normal(0, 0.002, n)) * close
    high = np.maximum(open_, close) + noise
    low = np.minimum(open_, close) - noise
    vol = np.abs(steps) * 1e4 + 1.0
    ro = generic_block_readout(open_, high, low, close)
    snap = measure_calibration(open_, vol, ro, instrument="synth",
                               calibrated_at="2026-07-27", t_set=T_SET)
    fin = np.isfinite(ro.atr_c) & (ro.atr_c > 0)
    kappa = float(np.nanmedian(ro.atr_c[fin] / open_[: len(ro.atr_c)][fin]))
    return snap, kappa, float(close[-1])


SNAP, KAPPA, SPOT = _snapshot()
T, R = 3, 0


# ── L-ARB ────────────────────────────────────────────────────────────────────
def test_put_call_parity_is_exact():
    """See the module under test for the definition."""
    chk = P.arbitrage_checks(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT)
    assert chk.put_call_parity_error < 1e-6, f"value: {chk.put_call_parity_error}"


def test_prices_are_convex_in_strike():
    """See the module under test for the definition."""
    chk = P.arbitrage_checks(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT)
    assert chk.min_butterfly >= -1e-9, f"value: {chk.min_butterfly}"


def test_calls_are_monotone_in_strike():
    chk = P.arbitrage_checks(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT)
    assert chk.monotone_in_strike


def test_overall_verdict_is_arbitrage_free():
    assert P.arbitrage_checks(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT).arbitrage_free


def test_checks_work_on_a_custom_strike_grid():
    ks = np.linspace(0.5, 1.5, 21) * SPOT
    chk = P.arbitrage_checks(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT, strikes=ks)
    assert chk.arbitrage_free


def test_without_martingale_the_parity_breaks():
    """See the module under test for the definition."""
    ks = np.linspace(0.8, 1.2, 9) * SPOT
    calls = np.array([P.call(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT,
                             strike=float(k), martingale=False) for k in ks])
    puts = np.array([P.put(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT,
                           strike=float(k), martingale=False) for k in ks])
    err = float(np.max(np.abs((calls - puts) - (SPOT - ks))))
    assert err > 1e-6, "check failed"


# ── L-GREEK ──────────────────────────────────────────────────────────────────
def _greeks(**kw):
    return P.greeks(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT,
                    strike=SPOT, bars_per_year=8760.0, **kw)


def test_delta_is_between_zero_and_one():
    g = _greeks(sigma_ann=0.5)
    assert 0.0 <= g.delta <= 1.0


def test_gamma_is_non_negative():
    """See the module under test for the definition."""
    assert _greeks(sigma_ann=0.5).gamma >= -1e-6


def test_vega_is_positive():
    """See the module under test for the definition."""
    assert _greeks(sigma_ann=0.5).vega > 0


def test_theta_is_non_positive_for_atm_call():
    """See the module under test for the definition."""
    assert _greeks(sigma_ann=0.5).theta <= 1e-6


def test_delta_approaches_bs_for_atm():
    """See the module under test for the definition."""
    g = _greeks(sigma_ann=0.5)
    assert abs(g.delta - 0.5) < 0.25
    assert abs(g.bs_delta - 0.5) < 0.25
    assert g.delta_gap_vs_bs == pytest.approx(abs(g.delta - g.bs_delta))


def test_deep_itm_call_has_delta_near_one():
    g = P.greeks(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT,
                 strike=SPOT * 0.5, sigma_ann=0.5, bars_per_year=8760.0)
    assert g.delta > 0.9


def test_deep_otm_call_has_delta_near_zero():
    g = P.greeks(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT,
                 strike=SPOT * 2.0, sigma_ann=0.5, bars_per_year=8760.0)
    assert g.delta < 0.1


def test_measured_f_produces_a_smile_unlike_black_scholes():
    """See the module under test for the definition."""
    vol = P.variance_strike(SNAP, horizon=T, regime=R, kappa=KAPPA,
                            bars_per_year=8760.0) / 100.0
    t_years = T / 8760.0
    sigma_T = vol * np.sqrt(t_years)

    ratios = {}
    for z in (-1.0, -0.5, 0.0, 0.5, 1.0):
        k = SPOT * float(np.exp(z * sigma_T))
        ours = P.call(SNAP, horizon=T, regime=R, kappa=KAPPA, spot=SPOT, strike=k)
        bs = P.bs_call(SPOT, k, vol, t_years)
        if bs > 1e-10:
            ratios[z] = ours / bs

    assert len(ratios) >= 4, f"value: {ratios}"
    spread = max(ratios.values()) - min(ratios.values())
    assert spread > 0.02, (
        f"value:{ratios}value: "
        "check failed"
    )
