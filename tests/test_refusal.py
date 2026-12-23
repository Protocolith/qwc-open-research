# SPDX-License-Identifier: Apache-2.0
"""The acceptance gate must refuse a series on which one of its axioms does not hold."""
from conftest import synthetic_ohlcv

from neozork.qwc_v3 import T_SET, generic_block_readout, measure_calibration, run_acceptance


def _report(linked: bool) -> dict:
    d = synthetic_ohlcv(linked=linked)
    readout = generic_block_readout(d["open"], d["high"], d["low"], d["close"])
    snap = measure_calibration(d["open"], d["tick_volume"], readout, instrument="SYNTHETIC",
                               calibrated_at="2026-12-23", t_set=T_SET)
    return run_acceptance(d["open"], d["tick_volume"], readout, snap)


def test_linked_series_is_accepted():
    assert _report(True)["publish_allowed"] is True


def test_series_without_volume_volatility_link_is_refused():
    report = _report(False)
    assert report["publish_allowed"] is False
    assert report["axioms"]["A3_thermostat"]["passed"] is False
