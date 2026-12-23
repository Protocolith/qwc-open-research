# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""Regression test for L-SHIFT: an injected variance regime-change must spike the drift."""
import numpy as np

from neozork.qwc_v3.shift import distribution_drift, drift_zscore, wasserstein1


def test_drift_spikes_at_regime_change():
    rng = np.random.default_rng(11)
    # calm variance, then a sharp variance jump halfway (a regime change on the increments)
    calm = rng.normal(0, 1.0, 8000)
    storm = rng.normal(0, 4.0, 8000)
    x = np.cumsum(np.concatenate([calm, storm]))       # level series; increments change regime
    idx, drift = distribution_drift(x, window=500, step=100)
    z = drift_zscore(drift)
    # the peak drift must land near the 8000-increment boundary
    peak_i = idx[int(np.argmax(drift))]
    assert abs(peak_i - 8000) < 1200
    assert np.max(z) > 3.0                              # a clear anomaly spike


def test_wasserstein_zero_for_identical():
    a = np.linspace(-1, 1, 500)
    assert wasserstein1(a, a) < 1e-9
    assert wasserstein1(a, a + 5.0) > 4.0               # a pure shift of 5 -> distance ~5
