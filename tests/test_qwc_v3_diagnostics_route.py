# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""Test the /v3/qwc/diagnostics handler (pure, no auth/DB) end to end."""
import asyncio
import numpy as np
from server.routes.qwc_v3 import diagnostics, DiagnosticsRequest


def _run(price):
    return asyncio.new_event_loop().run_until_complete(
        diagnostics(DiagnosticsRequest(values=list(price), is_price=True)))


def test_diagnostics_random_walk_normal():
    rng = np.random.default_rng(0)
    price = 100 * np.exp(np.cumsum(rng.standard_normal(6000) * 0.01))
    r = _run(price)
    assert 0.4 < r.diffusion_exponent_H < 0.6
    assert "normal" in r.diffusion_class
    assert r.non_predictive_note


def test_diagnostics_fat_tails_flagged():
    rng = np.random.default_rng(1)
    price = 100 * np.exp(np.cumsum(rng.standard_t(df=3, size=8000) * 0.004))
    r = _run(price)
    assert r.tail_index_alpha is not None and r.tail_index_alpha < 4.5     # fat
    assert r.tail_dark_fraction is not None and r.tail_dark_fraction > 0.1
    assert r.n == 8000


def test_diagnostics_ldisp_and_invariant_boundary():
    """See the module under test for the definition."""
    rng = np.random.default_rng(11)
    price = 100 * np.exp(np.cumsum(rng.standard_normal(8000) * 0.01))
    r = _run(price)
    assert r.volatility_clustered is False
    assert set(r.variance_forecast_qlike) == {"L-DISP", "HAR-RV", "EWMA", "AR(1)", "mean-22"}
    assert r.variance_forecast_best_model in r.variance_forecast_qlike
    assert "PARITY" in r.variance_forecast_edge_status
    assert r.invariant_boundary_holds is True
    assert abs(r.invariant_direction_auc - 0.5) < 0.03
    assert r.invariant_status == "boundary-proven-both"


def test_diagnostics_conformal_fields():
    rng = np.random.default_rng(12)
    price = 100 * np.exp(np.cumsum(rng.standard_normal(12000) * 0.01))
    r = _run(price)
    assert r.conformal_target == 0.75
    assert set(r.conformal_split_coverage) == {"1", "4", "8"}
    assert r.conformal_split_consistent is True
    assert r.conformal_aci_bound_satisfied is True
    assert all(abs(v - 0.75) < 0.05 for v in r.conformal_aci_coverage.values())
    assert "PARITY" in r.conformal_status
