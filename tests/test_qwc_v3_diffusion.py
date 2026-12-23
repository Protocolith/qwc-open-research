# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""Regression test for L-DIFF: a random walk must measure H≈0.5; a mean-reverting series H<0.5."""
import numpy as np

from neozork.qwc_v3.diffusion import diffusion_exponent, diffusion_class


def test_random_walk_is_normal_diffusion():
    rng = np.random.default_rng(3)
    x = np.cumsum(rng.standard_normal(30000))     # Brownian motion -> H≈0.5
    h = diffusion_exponent(x)
    assert h is not None and abs(h - 0.5) < 0.05
    assert "normal" in diffusion_class(h)


def test_mean_reverting_is_subdiffusive():
    rng = np.random.default_rng(3)
    n = 30000
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.7 * x[i - 1] + rng.standard_normal()   # stationary AR(1) -> H<0.5
    h = diffusion_exponent(x)
    assert h is not None and h < 0.45
    assert "sub-diffusive" in diffusion_class(h)


def test_short_series_returns_none():
    assert diffusion_exponent(np.arange(50.0)) is None
