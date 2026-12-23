# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""Regression tests for L-ENTROPY & L-EVT."""
import numpy as np

from neozork.qwc_v3.entropy import differential_entropy, entropy_production_rate, hill_tail_index


def test_gaussian_entropy_matches_closed_form():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 2.0, 200000)
    h = differential_entropy(x)
    exact = 0.5 * np.log(2 * np.pi * np.e * 4.0)   # 0.5 ln(2πe σ²)
    assert abs(h - exact) < 0.05


def test_entropy_production_rate_half_for_random_walk():
    rng = np.random.default_rng(2)
    x = np.cumsum(rng.standard_normal(40000))       # Brownian -> slope ≈ 0.5
    r = entropy_production_rate(x)
    assert r is not None and abs(r - 0.5) < 0.08


def test_hill_flags_fat_tails():
    rng = np.random.default_rng(2)
    a_gauss = hill_tail_index(rng.standard_normal(200000))
    a_fat = hill_tail_index(rng.standard_t(df=3, size=200000))
    assert a_fat < 4.0 < a_gauss                    # t(3) fat (α≈3) vs Gaussian thin
