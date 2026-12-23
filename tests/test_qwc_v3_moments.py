# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""See the module under test for the definition."""
import math

import numpy as np
import pytest

from neozork.qwc_v3.moments import (
    benjamini_hochberg,
    dagostino_skew_test,
    hill_alpha,
    skew_panel,
    tail_asymmetry,
)


def test_hill_recovers_pareto_index():
    rng = np.random.default_rng(0)
    for true_alpha in (1.5, 2.5, 4.0):
        sample = rng.pareto(true_alpha, 60000) + 1.0
        assert hill_alpha(sample, 3000) == pytest.approx(true_alpha, rel=0.12)


def test_hill_rejects_degenerate_input():
    assert math.isnan(hill_alpha(np.array([1.0, 2.0]), 5))
    assert math.isnan(hill_alpha(np.zeros(100), 5))
    assert math.isnan(hill_alpha(np.ones(100), 1))


def test_symmetric_tails_are_reported_as_symmetric():
    """See the module under test for the definition."""
    rng = np.random.default_rng(1)
    r = rng.standard_t(df=3, size=40000) * 0.01
    res = tail_asymmetry(r, n_boot=200)
    assert not res.asymmetric, (
        f"value: "
        f"value: {res.difference:.3f}value:{res.ci_low:.3f}, {res.ci_high:.3f}]"
    )


def test_asymmetric_tails_are_detected():
    """See the module under test for the definition."""
    rng = np.random.default_rng(2)
    n = 40000
    right = rng.pareto(1.8, n) * 0.01
    left = -rng.pareto(4.5, n) * 0.01
    r = np.where(rng.random(n) < 0.5, right, left)
    res = tail_asymmetry(r, n_boot=200)
    assert res.asymmetric
    assert res.alpha_right < res.alpha_left, "check failed"
    assert res.difference > 0


def test_tail_asymmetry_reports_both_sides_and_tail_size():
    rng = np.random.default_rng(3)
    r = rng.standard_t(df=3, size=20000) * 0.01
    res = tail_asymmetry(r, frac=0.05, n_boot=100)
    assert np.isfinite(res.alpha_left) and np.isfinite(res.alpha_right)
    assert res.n_tail == int(20000 * 0.05)


def test_tail_asymmetry_survives_insufficient_data():
    res = tail_asymmetry(np.array([0.01, -0.01, 0.02]), n_boot=20)
    assert not res.asymmetric


def test_dagostino_matches_scipy():
    skewtest = pytest.importorskip("scipy.stats").skewtest
    rng = np.random.default_rng(4)
    for x in (rng.standard_normal(5000), rng.gamma(2, 1, 5000),
              rng.standard_t(3, 5000), rng.exponential(1, 3000)):
        b1, z, p = dagostino_skew_test(x)
        ref_z, ref_p = skewtest(x)
        assert z == pytest.approx(ref_z, rel=1e-10)
        assert p == pytest.approx(ref_p, rel=1e-8, abs=1e-300)


def test_dagostino_matches_scipy_skew_value():
    skew = pytest.importorskip("scipy.stats").skew
    rng = np.random.default_rng(5)
    x = rng.gamma(2, 1, 4000)
    assert dagostino_skew_test(x)[0] == pytest.approx(skew(x), rel=1e-10)


def test_dagostino_needs_eight_points():
    assert math.isnan(dagostino_skew_test(np.arange(7.0))[0])


def test_dagostino_quiet_on_normal():
    rng = np.random.default_rng(6)
    _, _, p = dagostino_skew_test(rng.standard_normal(20000))
    assert p > 0.01


def test_bh_rejects_nothing_when_all_null():
    rng = np.random.default_rng(7)
    p = rng.random(1000)
    assert benjamini_hochberg(p, 0.05).sum() <= 50


def test_bh_rejects_clear_signal():
    p = np.array([1e-10, 1e-9, 1e-8, 0.5, 0.6, 0.9])
    flags = benjamini_hochberg(p, 0.05)
    assert flags[:3].all() and not flags[3:].any()


def test_bh_is_less_conservative_than_bonferroni():
    """See the module under test for the definition."""
    p = np.array([0.001, 0.008, 0.02, 0.03, 0.04, 0.2, 0.5])
    assert benjamini_hochberg(p, 0.05).sum() >= (p < 0.05 / len(p)).sum()


def test_bh_handles_empty():
    assert len(benjamini_hochberg(np.array([]), 0.05)) == 0


def test_panel_detects_significant_skew_per_asset():
    rng = np.random.default_rng(8)
    series = {f"A{i}": rng.gamma(2, 1, 4000) for i in range(10)}
    panel = skew_panel(series)
    assert panel.n_assets == 10
    assert panel.n_significant == 10
    assert panel.median_skew > 0


def test_panel_reports_mixed_signs_as_not_universal():
    """See the module under test for the definition."""
    rng = np.random.default_rng(9)
    series = {f"R{i}": rng.gamma(2, 1, 4000) for i in range(5)}
    series.update({f"L{i}": -rng.gamma(2, 1, 4000) for i in range(5)})
    panel = skew_panel(series)
    assert panel.n_significant == 10
    assert not panel.universal_sign


def test_panel_with_one_sign_is_universal():
    rng = np.random.default_rng(10)
    panel = skew_panel({f"R{i}": rng.gamma(2, 1, 4000) for i in range(6)})
    assert panel.universal_sign


def test_panel_leaves_normal_assets_insignificant():
    rng = np.random.default_rng(11)
    panel = skew_panel({f"N{i}": rng.standard_normal(4000) for i in range(8)})
    assert panel.n_significant <= 1


def test_moment_exists_follows_the_alpha_rule():
    """See the module under test for the definition."""
    from neozork.qwc_v3.moments import moment_exists

    assert moment_exists(2.4, 3) is False
    assert moment_exists(3.5, 3) is True
    assert moment_exists(1.8, 2) is False
    assert moment_exists(2.5, 2) is True
    assert moment_exists(3.9, 4) is False
    assert moment_exists(None, 3) is None
    assert moment_exists(float("nan"), 3) is None


def test_sample_skew_is_large_where_the_moment_does_not_exist():
    """See the module under test for the definition."""
    from neozork.qwc_v3.moments import moment_exists

    rng = np.random.default_rng(20)
    r = rng.standard_t(df=3, size=20000) * 0.004
    b1, _, _ = dagostino_skew_test(r)
    alpha = hill_alpha(np.abs(r), int(len(r) * 0.05))

    assert abs(b1) > 0.5, "check failed"
    assert moment_exists(alpha, 3) is False, (
        f"value:{alpha:.2f} value:"
    )
