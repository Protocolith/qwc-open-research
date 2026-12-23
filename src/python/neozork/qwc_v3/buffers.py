# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Named per-bar buffers (contract §6) — purpose-named, not b0-b28.

Buffers are computed only from a snapshot whose acceptance run passed; the caller
is responsible for enforcing that (this module re-checks the flag if provided).
"""

from __future__ import annotations

import numpy as np

from .calibration import CalibrationSnapshot, causal_rel_vol
from .laws import confidence_decay_rate, corridor_half_width, hold_probability
from .readout import WaveReadout


def compute_buffers(
    open_: np.ndarray,
    tick_volume: np.ndarray,
    readout: WaveReadout,
    snapshot: CalibrationSnapshot,
    *,
    reversal_projection: np.ndarray | None = None,
    acceptance_passed: bool | None = None,
) -> dict[str, np.ndarray]:
    """All §6 buffers for a series. NaN where the contract says 'not published'.

    `reversal_projection` is the reader's R(i) for the corridor centre; when the
    readout does not supply one, the corridor is centred on the current open
    (documented degenerate centre — widths remain law-governed either way).
    """
    if acceptance_passed is False:
        raise ValueError("acceptance failed for this instrument; publishing buffers is forbidden")
    n = len(open_)
    rel_vol = causal_rel_vol(tick_volume)
    regime = (rel_vol >= snapshot.rel_vol_threshold).astype(float)
    regime[~np.isfinite(rel_vol)] = np.nan

    in_leg = (
        (readout.age >= 1)
        & (readout.direction != 0)
        & np.isfinite(readout.extension)
        & np.isfinite(regime)
    )
    centre = open_.astype(float) if reversal_projection is None else reversal_projection

    hold = {t: np.full(n, np.nan) for t in snapshot.t_set}
    decay = np.full(n, np.nan)
    corridor_low = np.full(n, np.nan)
    corridor_high = np.full(n, np.nan)
    widths = {
        r: corridor_half_width(snapshot, horizon=3, regime=r, coverage=0.75) for r in (0, 1)
    }
    for i in np.flatnonzero(in_leg):
        r = int(regime[i])
        e = float(readout.extension[i])
        for t in snapshot.t_set:
            hold[t][i] = hold_probability(snapshot, e, t, r)
        decay[i] = confidence_decay_rate(snapshot, e, snapshot.t_set[0], r)
        width_price = widths[r] * readout.atr_c[i]
        corridor_low[i] = centre[i] - width_price
        corridor_high[i] = centre[i] + width_price

    local_sigma = np.full(n, np.nan)
    defined = np.isfinite(regime)
    local_sigma[defined] = np.array(
        [snapshot.sigma_by_regime[int(r)] for r in regime[defined]]
    )

    buffers: dict[str, np.ndarray] = {
        "wave_extension": readout.extension,
        "wave_direction": readout.direction.astype(float),
        "confidence_decay_rate": decay,
        "corridor_low": corridor_low,
        "corridor_high": corridor_high,
        "structural_coinflip_flag": (readout.age == 0).astype(float),
        "volume_regime": regime,
        "local_sigma": local_sigma,
    }
    for t in snapshot.t_set:
        buffers[f"hold_probability_t{t}"] = hold[t]
    return buffers
