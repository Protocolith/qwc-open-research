# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Persistence store round-trip tests for QWC v3 calibration snapshots."""

import csv
from pathlib import Path

import numpy as np
import pytest

from neozork.qwc_v3 import T_SET, generic_block_readout, measure_calibration, run_acceptance
from neozork.qwc_v3.store import list_instruments, load_snapshot, save_snapshot

ROOT = Path(__file__).resolve().parents[2]
CALIB_CSV = Path(__file__).resolve().parent / "data/synthetic_calib.csv"


@pytest.fixture(scope="module")
def snap():
    rows = list(csv.DictReader(open(CALIB_CSV)))
    d = {k: np.array([float(r[k]) for r in rows]) for k in ("open", "high", "low", "close", "tick_volume")}
    ro = generic_block_readout(d["open"], d["high"], d["low"], d["close"])
    s = measure_calibration(d["open"], d["tick_volume"], ro, instrument="BTCUSDT_1h",
                            calibrated_at="2026-07-21", t_set=T_SET)
    report = run_acceptance(d["open"], d["tick_volume"], ro, s)
    return s, report


def test_save_reload_preserves_identity_and_samples(snap, tmp_path):
    snapshot, report = snap
    save_snapshot(tmp_path, snapshot, report)
    reloaded, meta = load_snapshot(tmp_path, "BTCUSDT_1h")
    assert reloaded.content_sha256 == snapshot.content_sha256
    assert reloaded.sigma_by_regime == snapshot.sigma_by_regime
    for key, arr in snapshot.projected_samples.items():
        assert np.array_equal(reloaded.projected_samples[key], arr)
    assert meta["publish_allowed"] is True


def test_list_instruments(snap, tmp_path):
    snapshot, report = snap
    save_snapshot(tmp_path, snapshot, report)
    rows = list_instruments(tmp_path)
    assert len(rows) == 1 and rows[0]["instrument"] == "BTCUSDT_1h"


def test_missing_instrument_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_snapshot(tmp_path, "NOPE")
