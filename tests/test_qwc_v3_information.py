# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""Regression tests for L-INFO (predictable information) & L-MFRAC (multifractal width)."""
import numpy as np

from neozork.qwc_v3.information import predictable_information, multifractal_width, predictability_half_life


def test_iid_has_no_predictable_information():
    rng = np.random.default_rng(4)
    r = rng.standard_normal(20000)                 # i.i.d. -> efficient -> excess MI ≈ 0
    assert abs(predictable_information(r, horizon=1)) < 0.01


def test_ar1_has_predictable_information():
    rng = np.random.default_rng(4)
    n = 20000; r = np.zeros(n)
    for i in range(1, n):
        r[i] = 0.6 * r[i - 1] + rng.standard_normal()   # AR(1) -> predictable -> excess MI > 0
    assert predictable_information(r, horizon=1) > 0.05


def test_random_walk_is_monofractal():
    rng = np.random.default_rng(4)
    x = np.cumsum(rng.standard_normal(20000))
    w = multifractal_width(x)
    assert w is not None and abs(w) < 0.12          # plain random walk ≈ monofractal


def test_half_life_none_when_no_signal():
    rng = np.random.default_rng(4)
    assert predictability_half_life(rng.standard_normal(20000)) is None   # i.i.d. -> no signal


def test_half_life_finite_for_ar1():
    rng = np.random.default_rng(4)
    n = 20000; r = np.zeros(n)
    for i in range(1, n):
        r[i] = 0.6 * r[i - 1] + rng.standard_normal()
    hl = predictability_half_life(r)
    assert hl is not None and hl >= 1


def _garch_info(n, seed=1):
    import math
    g = np.random.default_rng(seed)
    r = np.empty(n)
    h = 1.0
    for i in range(n):
        r[i] = math.sqrt(h) * g.standard_normal()
        h = 0.01 + 0.12 * r[i] ** 2 + 0.87 * h
    return r


def test_garch_martingale_has_total_bits_but_no_directional_bits():
    """See the module under test for the definition."""
    from neozork.qwc_v3.information import (directional_information, magnitude_information,
                                            predictable_information)
    r = _garch_info(20_000)
    assert predictable_information(r, 1) > 0.02
    assert abs(directional_information(r, 1)) < 0.003
    assert magnitude_information(r, 1) > 0.02


def test_directional_bits_detect_autocorrelation():
    from neozork.qwc_v3.information import directional_information, magnitude_information
    g = np.random.default_rng(2)
    e = g.standard_normal(20_000)
    x = np.empty_like(e)
    x[0] = e[0]
    for i in range(1, len(e)):
        x[i] = 0.3 * x[i - 1] + e[i]
    assert directional_information(x, 1) > 0.02
    assert magnitude_information(x, 1) < 0.01


def test_directional_and_magnitude_bits_zero_on_brownian():
    from neozork.qwc_v3.information import directional_information, magnitude_information
    r = np.random.default_rng(3).standard_normal(20_000)
    assert abs(directional_information(r, 1)) < 0.002
    assert abs(magnitude_information(r, 1)) < 0.002


def test_directional_information_short_series_is_nan():
    from neozork.qwc_v3.information import directional_information, magnitude_information
    r = np.random.default_rng(4).standard_normal(300)
    assert np.isnan(directional_information(r, 1))
    assert np.isnan(magnitude_information(r, 1))
