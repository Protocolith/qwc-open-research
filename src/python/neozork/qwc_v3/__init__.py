# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""QWC v3 reference implementation (Phase 1) — normative source: specs/qwc_math_contract_v3.md.

This package implements ONLY the theoretical/proven layer of the contract: the wave
readout interface, the measured object F, axioms A1-A4, the normative laws
(L-DPF, L-THETA, L-ARC, L-IOM/SM, thermostat, closure, confidence-rank diagnostic),
the named buffers of §6, and the acceptance procedure of §7. The practice layer
(trading rules, edges, costs) is contractually out of scope and MUST NOT be added here.

Independent of the earlier, unpublished first-generation engine: imports nothing from it.
"""

from .readout import WaveReadout, atr_confirmed, generic_block_readout
from .calibration import CalibrationSnapshot, measure_calibration
from .laws import (
    confidence_decay_rate,
    confidence_rank_diag,
    corridor_half_width,
    hold_probability,
    hold_probability_gaussian,
    make_composite,
)
from .acceptance import run_acceptance
from .buffers import compute_buffers

CONTRACT = "qwc_math_contract_v3"
CONTRACT_VERSION = "2026-07-15"
E_EDGES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
T_SET = (1, 2, 3, 5, 8)
N_MIN_DIST = 2000
MIN_CALIBRATION_BARS = 5000

__all__ = [
    "CONTRACT",
    "CONTRACT_VERSION",
    "E_EDGES",
    "T_SET",
    "N_MIN_DIST",
    "MIN_CALIBRATION_BARS",
    "WaveReadout",
    "atr_confirmed",
    "generic_block_readout",
    "CalibrationSnapshot",
    "measure_calibration",
    "hold_probability",
    "hold_probability_gaussian",
    "confidence_decay_rate",
    "corridor_half_width",
    "confidence_rank_diag",
    "make_composite",
    "run_acceptance",
    "compute_buffers",
]
