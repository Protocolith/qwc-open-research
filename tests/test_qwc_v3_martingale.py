# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""See the module under test for the definition."""
import math

import numpy as np
import pytest

from neozork.qwc_v3.martingale import (
    _chi2_sf,
    _norm_sf,
    diagnose,
    ljung_box,
    mean_tstat,
    variance_ratio,
)


def _bm(n=20000, seed=0, drift=0.0, sigma=0.01):
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.standard_normal(n) * sigma + drift)


def test_chi2_matches_scipy():
    """See the module under test for the definition."""
    chi2 = pytest.importorskip("scipy.stats").chi2
    for k in (1, 2, 3, 5, 10, 20, 25):
        for x in (0.5, 2.0, 5.0, 12.0, 30.0, 60.0):
            assert _chi2_sf(x, k) == pytest.approx(chi2.sf(x, k), abs=1e-9)


def test_normal_tail_matches_scipy():
    norm = pytest.importorskip("scipy.stats").norm
    for z in (0.0, 0.5, 1.0, 1.96, 3.0, 5.0):
        assert _norm_sf(z) == pytest.approx(norm.sf(z), abs=1e-12)


def test_chi2_edge_cases():
    assert _chi2_sf(0.0, 5) == 1.0
    assert _chi2_sf(-1.0, 5) == 1.0
    assert _chi2_sf(10.0, 0) == 1.0


def test_mean_tstat_zero_on_driftless_walk():
    t, p = mean_tstat(np.diff(_bm(seed=1)))
    assert abs(t) < 3.0 and p > 0.003


def test_mean_tstat_catches_drift():
    t, p = mean_tstat(np.diff(_bm(seed=2, drift=0.004)))
    assert t > 10.0 and p < 1e-10


def test_mean_tstat_degenerate_input():
    assert math.isnan(mean_tstat(np.array([1.0, 2.0]))[0])
    assert math.isnan(mean_tstat(np.zeros(100))[0])


def test_variance_ratio_is_one_for_random_walk():
    vr, z, p = variance_ratio(_bm(seed=3), q=2)
    assert vr == pytest.approx(1.0, abs=0.05)
    assert p > 0.01


def test_variance_ratio_above_one_for_trending_series():
    """See the module under test for the definition."""
    rng = np.random.default_rng(4)
    n = 20000
    e = rng.standard_normal(n) * 0.01
    r = np.empty(n)
    r[0] = e[0]
    for i in range(1, n):
        r[i] = 0.3 * r[i - 1] + e[i]
    vr, z, p = variance_ratio(np.cumsum(r), q=2)
    assert vr > 1.1 and p < 0.01


def test_variance_ratio_below_one_for_mean_reverting_series():
    rng = np.random.default_rng(5)
    n = 20000
    e = rng.standard_normal(n) * 0.01
    r = np.empty(n)
    r[0] = e[0]
    for i in range(1, n):
        r[i] = -0.3 * r[i - 1] + e[i]
    vr, z, p = variance_ratio(np.cumsum(r), q=2)
    assert vr < 0.9 and p < 0.01


def test_variance_ratio_needs_enough_data():
    assert math.isnan(variance_ratio(np.arange(5.0), q=4)[0])
    assert math.isnan(variance_ratio(_bm(n=100), q=1)[0])


def test_variance_ratio_robust_to_volatility_clustering():
    """See the module under test for the definition."""
    rng = np.random.default_rng(6)
    n = 20000
    vol = 0.01 * np.exp(np.cumsum(rng.standard_normal(n) * 0.02) * 0.5)
    r = rng.standard_normal(n) * vol
    vr, z, p = variance_ratio(np.cumsum(r), q=2)
    assert p > 0.01, f"value:{vr}, p={p}"


# ── Ljung–Box ────────────────────────────────────────────────────────────────
def test_ljung_box_quiet_on_white_noise():
    rng = np.random.default_rng(8)
    _, p = ljung_box(rng.standard_normal(20000), lags=10)
    assert p > 0.01


def test_ljung_box_catches_autocorrelation():
    rng = np.random.default_rng(9)
    n = 20000
    x = np.empty(n)
    x[0] = rng.standard_normal()
    for i in range(1, n):
        x[i] = 0.4 * x[i - 1] + rng.standard_normal()
    q, p = ljung_box(x, lags=10)
    assert q > 100 and p < 1e-10


def test_ljung_box_needs_enough_data():
    assert math.isnan(ljung_box(np.arange(5.0), lags=10)[0])


def test_false_rejection_rate_is_near_alpha():
    """See the module under test for the definition."""
    rng = np.random.default_rng(42)
    trials = 200
    rejected = sum(
        not diagnose(np.cumsum(rng.standard_normal(5000) * 0.01)).consistent_with_martingale
        for _ in range(trials)
    )
    rate = rejected / trials
    assert rate <= 0.10, f"value: {rate:.1%} value:"


def test_alpha_per_test_is_family_alpha_over_three():
    d = diagnose(_bm(n=5000), alpha=0.06)
    assert d.alpha_per_test == pytest.approx(0.02)


def test_drift_is_caught_by_the_mean_test_only():
    d = diagnose(_bm(seed=11, drift=0.003, n=5000))
    assert "mean" in d.rejected_by
    assert not d.consistent_with_martingale


def test_autocorrelation_is_caught_without_the_mean_test():
    """See the module under test for the definition."""
    rng = np.random.default_rng(12)
    n = 20000
    e = rng.standard_normal(n) * 0.01
    r = np.empty(n)
    r[0] = e[0]
    for i in range(1, n):
        r[i] = 0.35 * r[i - 1] + e[i]
    d = diagnose(np.cumsum(r))
    assert "mean" not in d.rejected_by
    assert {"variance_ratio", "ljung_box"} & set(d.rejected_by)


def test_diagnosis_reports_sample_size_of_increments():
    d = diagnose(_bm(n=5000))
    assert d.n == 4999


def test_mean_tstat_is_robust_to_autocorrelation():
    """See the module under test for the definition."""
    rng = np.random.default_rng(12)
    n = 20000
    e = rng.standard_normal(n) * 0.01
    r = np.empty(n)
    r[0] = e[0]
    for i in range(1, n):
        r[i] = 0.35 * r[i - 1] + e[i]

    t_hac, p_hac = mean_tstat(r)
    t_naive = float(r.mean()) / (float(r.std(ddof=1)) / math.sqrt(n))

    assert abs(t_hac) < abs(t_naive), "check failed"
    assert p_hac > 0.02, f"value:{t_hac}, p={p_hac}"


def test_hac_still_detects_real_drift():
    """See the module under test for the definition."""
    rng = np.random.default_rng(13)
    t, p = mean_tstat(rng.standard_normal(20000) * 0.01 + 0.004)
    assert t > 20.0 and p < 1e-20


def test_hac_lags_can_be_set_explicitly():
    x = _bm(n=5000)
    r = np.diff(x)
    assert mean_tstat(r, hac_lags=0)[0] == pytest.approx(
        float(r.mean()) / (float(np.sqrt((r - r.mean()) @ (r - r.mean()) / len(r))) / math.sqrt(len(r))),
        rel=1e-6,
    ), "check failed"
