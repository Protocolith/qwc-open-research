# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""See the module under test for the definition."""
import math

import numpy as np
import pytest

from neozork.qwc_v3.conformal import (
    adaptive_conformal,
    conformal_quantile,
    diagnose as conformal_diagnose,
    nonoverlapping_scores,
    split_conformal,
)
from neozork.qwc_v3.readout import generic_block_readout
from neozork.qwc_v3.state import (
    diagnose as state_diagnose,
    folded_correlation,
    leg_displacements,
    naive_correlation,
)


def _garch(n, seed=1):
    g = np.random.default_rng(seed)
    r = np.empty(n)
    h = 1.0
    for i in range(n):
        r[i] = math.sqrt(h) * g.standard_normal()
        h = 0.01 + 0.12 * r[i] ** 2 + 0.87 * h
    return r


def _ohlc(o):
    c = np.r_[o[1:], o[-1]]
    return o, np.maximum(o, c) + 0.1, np.minimum(o, c) - 0.1, c


# ================================================================ L-CONFORMAL
def test_nonoverlapping_scores_step():
    x = np.arange(20.0) ** 2
    u = nonoverlapping_scores(x, 4)
    np.testing.assert_allclose(u, np.abs(x[4:] - x[:-4])[::4])
    assert len(nonoverlapping_scores(x[:3], 4)) == 0


def test_conformal_quantile_order_statistic():
    s = np.arange(1.0, 101.0)                    # 1..100
    assert conformal_quantile(s, 0.25) == 76.0   # ceil(101*0.75)=76
    assert conformal_quantile(s[:2], 0.25) == math.inf


def test_split_holds_on_iid():
    g = np.random.default_rng(0)
    level = np.cumsum(g.standard_t(4, 40_000))
    for h in (1, 4, 8):
        sc = split_conformal(level, horizon=h)
        assert sc.guarantee_consistent is True
        assert abs(sc.coverage - 0.75) < 0.04


def test_split_fails_under_regime_shift_but_aci_holds():
    """See the module under test for the definition."""
    g = np.random.default_rng(1)
    inc = g.standard_normal(40_000)
    inc[20_000:] *= 2.0
    level = np.cumsum(inc)
    sc = split_conformal(level, horizon=1)
    assert sc.coverage < 0.6 and sc.guarantee_consistent is False
    aci = adaptive_conformal(level, horizon=1)
    assert aci.bound_satisfied is True
    assert abs(aci.coverage - 0.75) < 0.02


def test_aci_bound_is_a_theorem_even_with_large_gamma():
    """See the module under test for the definition."""
    level = np.cumsum(_garch(30_000))
    aci = adaptive_conformal(level, horizon=1, gamma=0.5, window=50)
    assert aci.bound_satisfied is True
    assert aci.infinite_fraction > 0.0


def test_aci_holds_on_garch():
    aci = adaptive_conformal(np.cumsum(_garch(40_000)), horizon=4)
    assert aci.bound_satisfied is True
    assert abs(aci.coverage - 0.75) < 0.03


def test_conformal_short_series_undetermined():
    d = conformal_diagnose(np.cumsum(np.random.default_rng(0).standard_normal(80)))
    assert d.split_consistent is None
    assert all(a.bound_satisfied is None for a in d.adaptive)


def test_conformal_diagnose_labels_status():
    d = conformal_diagnose(np.cumsum(np.random.default_rng(2).standard_normal(20_000)))
    assert d.status == "proven-correctness"
    assert "PARITY" in d.efficiency_status


# ================================================================ STATE/L2
def test_folded_formula_matches_simulation():
    """See the module under test for the definition."""
    g = np.random.default_rng(0)
    w = np.cumsum(g.standard_normal((300_000, 9)), axis=1)
    for a1, a2 in ((1, 3), (1, 9), (5, 9)):
        s = np.sign(w[:, a1 - 1])
        r = np.corrcoef(w[:, a1 - 1] * s, w[:, a2 - 1] * s)[0, 1]
        assert r == pytest.approx(folded_correlation(a1, a2), abs=0.006)
        assert abs(r - naive_correlation(a1, a2)) > 0.1


def test_leg_displacements_scale_is_known_at_anchor():
    """See the module under test for the definition."""
    g = np.random.default_rng(3)
    o = 100 + np.cumsum(g.standard_normal(3000))
    anchor = 70
    o2 = o.copy()
    o2[anchor + 1:anchor + 6] += 50.0
    w2 = leg_displacements(o2, generic_block_readout(*_ohlc(o2)), (1, 5))
    scale = np.mean(np.abs(np.diff(o[anchor - 14:anchor + 1])))
    row = 4
    assert w2[row, 0] == pytest.approx((o2[anchor + 1] - o2[anchor]) / scale)
    assert w2[row, 1] == pytest.approx((o2[anchor + 5] - o2[anchor]) / scale)


def test_state_ratio_is_scale_invariant():
    g = np.random.default_rng(4)
    o = 100 + np.cumsum(g.standard_normal(40_000))
    a = state_diagnose(o, generic_block_readout(*_ohlc(o)))
    b = state_diagnose(o * 1000.0, generic_block_readout(*_ohlc(o * 1000.0)))
    assert [p.ratio for p in a.pairs] == pytest.approx([p.ratio for p in b.pairs], rel=1e-9)


@pytest.mark.parametrize("name", ["bm", "t3", "garch"])
def test_state_consistent_for_martingales(name):
    g = np.random.default_rng(0)
    inc = {"bm": g.standard_normal(80_000), "t3": g.standard_t(3, 80_000),
           "garch": _garch(80_000)}[name]
    o = 100 + np.cumsum(inc)
    d = state_diagnose(o, generic_block_readout(*_ohlc(o)))
    assert d.lamperti_consistent is True
    assert d.deviation is None


def test_state_detects_momentum_and_mean_reversion():
    g = np.random.default_rng(5)
    e = g.standard_normal(80_000)
    inc = np.empty_like(e)
    inc[0] = e[0]
    for i in range(1, len(e)):
        inc[i] = 0.2 * inc[i - 1] + e[i]
    o = 100 + np.cumsum(inc)
    mom = state_diagnose(o, generic_block_readout(*_ohlc(o)))
    assert mom.lamperti_consistent is False and mom.deviation == "momentum"

    x = np.zeros(80_000)
    for i in range(1, len(x)):
        x[i] = 0.9 * x[i - 1] + e[i]
    o = 100 + x
    rev = state_diagnose(o, generic_block_readout(*_ohlc(o)))
    assert rev.lamperti_consistent is False and rev.deviation == "mean-reversion"


def test_state_short_series_undetermined():
    o = 100 + np.cumsum(np.random.default_rng(6).standard_normal(1000))
    d = state_diagnose(o, generic_block_readout(*_ohlc(o)))
    assert d.lamperti_consistent is None
