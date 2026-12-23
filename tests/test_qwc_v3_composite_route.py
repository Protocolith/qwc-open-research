# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
# -*- coding: utf-8 -*-
"""See the module under test for the definition."""
import asyncio

import numpy as np
import pytest

from server.routes.qwc_v3 import CompositeRequest, composite


def _run(legs, weights, diagnostics=True):
    return asyncio.new_event_loop().run_until_complete(
        composite(CompositeRequest(legs=legs, weights=weights, diagnostics=diagnostics)))


def _correlated_fat_legs(n=8000, seed=0):
    """See the module under test for the definition."""
    rng = np.random.default_rng(seed)
    common = rng.standard_t(df=2.5, size=n) * 0.004
    a = common + rng.standard_normal(n) * 0.001
    b = common + rng.standard_normal(n) * 0.001
    return {
        "A": list(100 * np.exp(np.cumsum(a))),
        "B": list(100 * np.exp(np.cumsum(b))),
    }


def test_weights_must_sum_to_zero():
    """See the module under test for the definition."""
    legs = _correlated_fat_legs(n=2500)
    with pytest.raises(Exception) as exc:
        _run(legs, {"A": 1.0, "B": 1.0}, diagnostics=False)
    assert "zero" in str(exc.value).lower()


def test_legs_and_weights_must_match():
    legs = _correlated_fat_legs(n=2500)
    with pytest.raises(Exception) as exc:
        _run(legs, {"A": 1.0, "C": -1.0}, diagnostics=False)
    assert "same symbols" in str(exc.value).lower()


def test_negative_prices_rejected():
    with pytest.raises(Exception) as exc:
        _run({"A": [1.0, -2.0, 3.0], "B": [1.0, 2.0, 3.0]},
             {"A": 1.0, "B": -1.0}, diagnostics=False)
    assert "positive" in str(exc.value).lower()


def test_formula_matches_contract():
    """See the module under test for the definition."""
    legs = {"A": [10.0, 20.0, 40.0], "B": [10.0, 10.0, 10.0]}
    r = _run(legs, {"A": 1.0, "B": -1.0}, diagnostics=False)
    expected = 100.0 * (np.log(legs["A"]) - np.log(legs["B"]))
    assert np.allclose(r.composite, expected)
    assert r.n == 3
    assert r.legs == ["A", "B"]


def test_composite_inherits_the_heavy_tail_of_its_legs():
    """See the module under test for the definition."""
    r = _run(_correlated_fat_legs(), {"A": 1.0, "B": -1.0})
    assert r.composite_tail_index_alpha is not None
    assert set(r.leg_tail_index_alpha) == {"A", "B"}
    assert all(v is not None for v in r.leg_tail_index_alpha.values())


def test_destroying_dependence_thins_the_tail():
    """See the module under test for the definition."""
    r = _run(_correlated_fat_legs(), {"A": 1.0, "B": -1.0})
    assert r.shuffled_tail_index_alpha is not None
    assert r.shuffled_tail_index_alpha > r.composite_tail_index_alpha, (
        "check failed"
        f"value:{r.composite_tail_index_alpha}, "
        f"value:{r.shuffled_tail_index_alpha}"
    )


def test_independent_legs_do_diversify():
    """See the module under test for the definition."""
    rng = np.random.default_rng(7)
    n = 8000
    legs = {
        "A": list(100 * np.exp(np.cumsum(rng.standard_t(df=2.5, size=n) * 0.004))),
        "B": list(100 * np.exp(np.cumsum(rng.standard_t(df=2.5, size=n) * 0.004))),
    }
    r = _run(legs, {"A": 1.0, "B": -1.0})
    heaviest = min(v for v in r.leg_tail_index_alpha.values() if v is not None)
    assert r.composite_tail_index_alpha > heaviest, (
        "check failed"
    )


def test_diagnostics_can_be_switched_off():
    r = _run(_correlated_fat_legs(n=2500), {"A": 1.0, "B": -1.0}, diagnostics=False)
    assert r.composite_tail_index_alpha is None
    assert r.leg_tail_index_alpha == {}
    assert r.n == 2500


def test_response_carries_the_non_predictive_note():
    """See the module under test for the definition."""
    r = _run(_correlated_fat_legs(n=2500), {"A": 1.0, "B": -1.0}, diagnostics=False)
    assert r.non_predictive_note
