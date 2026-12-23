# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""See the module under test for the definition."""
import numpy as np
import pytest

from neozork.qwc_v3.propagator import (
    characteristic_exponent_slope,
    df_at_horizon,
    diagnose,
    student_df,
)
from neozork.qwc_v3.thermostat import (
    diagnose_fdt,
    diagnose_thermo,
    response_after_shock,
    zeta_of_q,
)

N = 96_000


def _bm(n=N, seed=0, sigma=0.01):
    return np.random.default_rng(seed).standard_normal(n) * sigma


def _garch(n=N, omega=1e-8, a=0.12, b=0.87, seed=1):
    """See the module under test for the definition."""
    g = np.random.default_rng(seed)
    r = np.empty(n)
    s2 = omega / (1 - a - b)
    for i in range(n):
        r[i] = np.sqrt(s2) * g.standard_normal()
        s2 = omega + a * r[i] ** 2 + b * s2
    return r


def test_brownian_slope_is_exactly_two():
    """See the module under test for the definition."""
    assert characteristic_exponent_slope(_bm()) == pytest.approx(2.0, abs=0.05)


def test_fat_tails_give_subquadratic_slope():
    """See the module under test for the definition."""
    r = np.random.default_rng(3).standard_t(2.5, N)
    slope = characteristic_exponent_slope(r)
    assert slope < 1.7, f"value: {slope} value:"


def test_slope_needs_enough_data():
    assert np.isnan(characteristic_exponent_slope(np.zeros(50)))


def test_student_df_matches_scipy():
    """See the module under test for the definition."""
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(4)
    for true_df in (2.5, 3.0, 5.0, 10.0):
        x = rng.standard_t(true_df, 20000)
        z = (x - x.mean()) / x.std()
        assert student_df(z) == pytest.approx(stats.t.fit(z, floc=0.0)[0], abs=1e-3)


def test_student_df_recovers_true_value():
    rng = np.random.default_rng(5)
    for true_df in (3.0, 6.0):
        x = rng.standard_t(true_df, 40000)
        assert student_df((x - x.mean()) / x.std()) == pytest.approx(true_df, rel=0.15)


def test_student_df_returns_nan_on_short_sample():
    assert np.isnan(student_df(np.random.default_rng(6).standard_normal(50)))


def test_df_grows_with_horizon_for_fat_tails():
    """See the module under test for the definition."""
    r = np.random.default_rng(7).standard_t(2.5, N)
    d1, d16 = df_at_horizon(r, 1), df_at_horizon(r, 16)
    assert np.isfinite(d1) and np.isfinite(d16)
    assert d16 > d1, f"value: {d1:.2f}, h=16 → {d16:.2f}"


def test_heat_kernel_rejected_for_fat_tails():
    r = np.random.default_rng(8).standard_t(2.5, N)
    res = diagnose(r, horizons=(1, 4, 16, 64))
    assert res.subquadratic and res.flows_to_gaussian
    assert res.heat_kernel_rejected


def test_heat_kernel_not_rejected_for_brownian_motion():
    """See the module under test for the definition."""
    res = diagnose(_bm(), horizons=(1, 4, 16, 64))
    assert not res.subquadratic
    assert not res.heat_kernel_rejected


def test_verdict_requires_both_signs():
    """See the module under test for the definition."""
    res = diagnose(_bm(), horizons=(1, 4, 16))
    assert res.heat_kernel_rejected == (res.subquadratic and res.flows_to_gaussian)


# ── L-THERM ──────────────────────────────────────────────────────────────────
def test_brownian_zeta_is_exactly_q_over_two():
    """See the module under test for the definition."""
    r = _bm()
    for q in (1.0, 2.0, 4.0):
        assert zeta_of_q(r, q) == pytest.approx(q / 2.0, abs=0.05)


def test_brownian_is_not_declared_concave():
    """See the module under test for the definition."""
    d = diagnose_thermo(_bm())
    assert not d.concave
    assert d.einstein_second_order
    assert d.deviation_from_monofractal < 0.05


def test_volatility_clustering_makes_higher_moments_anomalous():
    """See the module under test for the definition."""
    d = diagnose_thermo(_garch())
    z2, z4 = d.zeta[2.0], d.zeta[4.0]
    assert d.einstein_second_order, f"value:{z2}"
    assert d.concave, f"ζ(4)={z4} value:{2 * z2}"


def test_einstein_holds_even_when_higher_moments_are_anomalous():
    """See the module under test for the definition."""
    d = diagnose_thermo(_garch())
    assert d.einstein_second_order and d.concave


def test_zeta_needs_enough_horizons():
    assert np.isnan(zeta_of_q(_bm(n=300), 2.0))


# ── L-FDT ────────────────────────────────────────────────────────────────────
def test_response_decays_after_shock_for_clustered_series():
    resp = response_after_shock(_garch(), lags=30)
    assert np.isfinite(resp).all()
    assert resp[0] > 1.0, "check failed"
    assert resp[-1] < resp[0], "check failed"


def test_fdt_holds_for_clustered_series():
    """See the module under test for the definition."""
    d = diagnose_fdt(_garch())
    assert d.fdt_holds
    assert d.response_acf_correlation > 0.9


def test_fdt_is_weaker_for_brownian_motion():
    """See the module under test for the definition."""
    bm_corr = diagnose_fdt(_bm()).response_acf_correlation
    garch_corr = diagnose_fdt(_garch()).response_acf_correlation
    assert garch_corr > bm_corr, f"value: {bm_corr:.3f} value: {garch_corr:.3f}"


def test_fdt_returns_nan_on_short_series():
    d = diagnose_fdt(np.random.default_rng(9).standard_normal(50))
    assert not d.fdt_holds
