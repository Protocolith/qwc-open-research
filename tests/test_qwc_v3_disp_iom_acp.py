# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""See the module under test for the definition."""
import numpy as np
import pytest

from neozork.qwc_v3.acp import (
    RESEARCH_ONLY_NOTE,
    evaluate,
    extension_z,
    precision_at_rate,
    pullback_events,
)
from neozork.qwc_v3.dispersion import (
    FORECAST_EDGE_STATUS,
    MODELS,
    clustering,
    diagnose,
    forecast_benchmark,
    qlike,
)
from neozork.qwc_v3.invariants import (
    auc_pvalue,
    boundary,
    invariant_proxy,
    mann_whitney_auc,
)
from neozork.qwc_v3.readout import generic_block_readout


def _garch(n, a=0.12, b=0.87, seed=1):
    g = np.random.default_rng(seed)
    r = np.empty(n)
    h = 1.0
    for i in range(n):
        r[i] = np.sqrt(h) * g.standard_normal()
        h = 1 - a - b + a * r[i] ** 2 + b * h
    return r


# ---------------------------------------------------------------- AUC
def test_auc_matches_bruteforce_with_ties():
    g = np.random.default_rng(3)
    s = g.integers(0, 5, 300).astype(float)
    y = g.random(300) < 0.4
    pos, neg = s[y], s[~y]
    brute = np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])
    assert mann_whitney_auc(s, y) == pytest.approx(brute, abs=1e-12)


def test_auc_extremes_and_degenerate():
    s = np.arange(10.0)
    assert mann_whitney_auc(s, s >= 5) == 1.0
    assert mann_whitney_auc(s, s < 5) == 0.0
    assert np.isnan(mann_whitney_auc(s, np.zeros(10, bool)))
    assert np.isnan(auc_pvalue(float("nan"), 5, 5))


def test_auc_pvalue_is_calibrated_under_null():
    g = np.random.default_rng(4)
    ps = []
    for _ in range(400):
        s = g.standard_normal(400)
        y = g.random(400) < 0.5
        ps.append(auc_pvalue(mann_whitney_auc(s, y), int(y.sum()), int((~y).sum())))
    assert 0.02 < np.mean(np.array(ps) < 0.05) < 0.09


# ---------------------------------------------------------------- L-IOM / L-SM
def test_invariant_proxy_is_scale_free_and_causal():
    g = np.random.default_rng(5)
    r = g.standard_normal(500)
    p = invariant_proxy(r, 32)
    assert len(p) == len(r) - 32
    np.testing.assert_allclose(invariant_proxy(r * 1000.0, 32), p, rtol=1e-9)
    r2 = r.copy()
    r2[32] = 1e6
    assert invariant_proxy(r2, 32)[0] == pytest.approx(p[0])


@pytest.mark.parametrize("name", ["bm", "garch", "t3"])
def test_boundary_holds_on_classic_processes(name):
    g = np.random.default_rng(0)
    x = {"bm": g.standard_normal(60_000), "garch": _garch(60_000),
         "t3": g.standard_t(3, 60_000)}[name]
    b = boundary(x)
    assert b.boundary_holds is True
    assert abs(b.direction_auc - 0.5) < 0.02
    assert abs(b.magnitude_auc - 0.5) < 0.02
    assert b.status == "boundary-proven-both"


def test_boundary_uses_effect_size_not_significance():
    """See the module under test for the definition."""
    b = boundary(_garch(78_000))
    assert b.magnitude_p < 1e-4
    assert abs(b.magnitude_auc - 0.5) < 0.03
    assert b.boundary_holds is True


def test_boundary_breaks_on_planted_signal():
    """See the module under test for the definition."""
    g = np.random.default_rng(6)
    x = g.standard_normal(20_000)
    p = invariant_proxy(x)
    sign = np.where(p > np.median(p), 1.0, -1.0) * np.where(g.random(len(p)) < 0.6, 1, -1)
    x[32:] = np.abs(x[32:]) * sign
    b = boundary(x)
    assert b.direction_auc > 0.55
    assert b.boundary_holds is False


def test_boundary_short_series_is_undetermined():
    assert boundary(np.random.default_rng(0).standard_normal(100)).boundary_holds is None


# ---------------------------------------------------------------- L-DISP
def test_clustering_silent_on_bm_loud_on_garch():
    q_bm, p_bm = clustering(np.random.default_rng(0).standard_normal(20_000))
    q_g, p_g = clustering(_garch(20_000))
    assert p_bm > 0.01
    assert p_g < 1e-10 and q_g > 100 * q_bm


def test_qlike_is_zero_at_perfect_forecast_and_penalises_underforecast():
    t = np.array([1.0, 2.0, 3.0])
    assert qlike(t, t) == pytest.approx(0.0)
    assert qlike(t, t * 0.5) > qlike(t, t * 1.5)


def test_forecast_benchmark_reports_all_models_out_of_sample():
    fb = forecast_benchmark(_garch(20_000))
    assert set(fb.qlike) == set(MODELS)
    assert fb.best_model in MODELS
    assert fb.n_test >= 80 and fb.n_train >= 200
    assert fb.qlike["HAR-RV"] < fb.qlike["mean-22"]


def test_forecast_benchmark_is_scale_invariant():
    """See the module under test for the definition."""
    x = _garch(20_000)
    a = forecast_benchmark(x).qlike
    b = forecast_benchmark(x * 37.0).qlike
    for m in MODELS:
        assert b[m] == pytest.approx(a[m], rel=1e-9)


def test_forecast_benchmark_too_short():
    fb = forecast_benchmark(np.random.default_rng(0).standard_normal(500))
    assert fb.qlike == {} and fb.best_model is None


def test_dispersion_diagnose_carries_panel_verdict():
    d = diagnose(_garch(10_000))
    assert d.clustered is True
    assert d.forecast_edge_status == FORECAST_EDGE_STATUS
    assert "PARITY" in d.forecast_edge_status


# ---------------------------------------------------------------- ACP
def _ohlc_from_open(o, g):
    c = np.r_[o[1:], o[-1]]
    h = np.maximum(o, c) + np.abs(g.standard_normal(len(o))) * 0.2
    lo = np.minimum(o, c) - np.abs(g.standard_normal(len(o))) * 0.2
    return o, h, lo, c


def test_pullback_event_definition():
    o = np.array([10.0, 11.0, 12.0, 11.0, 10.0, 10.0])
    d = np.array([1.0, 1.0, 1.0, -1.0, 0.0, 1.0])
    ev, ok = pullback_events(o, d, horizon=2)
    assert ok.tolist() == [True, False, True, True, False, False]
    assert ev.tolist()[:4] == [False, False, True, False]


def test_extension_z_matches_research_definition():
    g = np.random.default_rng(7)
    o = 100 + np.cumsum(g.standard_normal(300))
    z = extension_z(o, 60)
    for i in (60, 150, 299):
        w = o[i - 60:i + 1]
        ref = abs(o[i] - w.mean()) / (np.mean(np.abs(np.diff(w))) + 1e-12)
        assert z[i] == pytest.approx(ref, rel=1e-9)
    assert np.all(np.isnan(z[:60]))


def test_precision_at_rate():
    s = np.arange(10.0)
    y = s >= 8
    assert precision_at_rate(s, y, 0.2) == 1.0
    assert precision_at_rate(-s, y, 0.2) == 0.0


def test_acp_has_no_power_on_random_walk():
    g = np.random.default_rng(0)
    o, h, lo, c = _ohlc_from_open(100 + np.cumsum(g.standard_normal(20_000)), g)
    a = evaluate(o, generic_block_readout(o, h, lo, c))
    assert a.acp_has_ranking_power is False
    assert abs(a.acp_auc - 0.5) < 0.03
    assert a.status == "NOT-REPRODUCED" and "research-only" in a.note
    assert a.note == RESEARCH_ONLY_NOTE


def test_acp_finds_power_where_pullbacks_exist_but_trivial_does_better():
    """See the module under test for the definition."""
    g = np.random.default_rng(1)
    x = np.zeros(20_000)
    for i in range(1, len(x)):
        x[i] = 0.9 * x[i - 1] + g.standard_normal()
    o, h, lo, c = _ohlc_from_open(100 + x, g)
    a = evaluate(o, generic_block_readout(o, h, lo, c))
    assert a.acp_has_ranking_power is True
    assert a.acp_auc > 0.52
    assert a.trivial_auc > a.acp_auc


def test_acp_short_series_undetermined():
    g = np.random.default_rng(2)
    o, h, lo, c = _ohlc_from_open(100 + np.cumsum(g.standard_normal(150)), g)
    assert evaluate(o, generic_block_readout(o, h, lo, c)).acp_has_ranking_power is None
