# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Acceptance procedure (contract §3-§4, §7 step 4).

Runs every gate against a freshly measured calibration and an out-of-calibration
readout of the same series. Failing ANY blocking gate forbids publishing buffers
for the instrument (fail-closed); parameters must never be tuned to pass.
"""

from __future__ import annotations

import math

import numpy as np

from .calibration import CalibrationSnapshot, causal_rel_vol
from .laws import (
    corridor_coverage,
    corridor_half_width,
    hold_probability,
    hold_probability_gaussian,
    solve_half_width,
)
from .readout import WaveReadout

E_EDGES = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)


def _cell_masks(extension: np.ndarray, edges: tuple[float, ...]) -> list[np.ndarray]:
    return [
        (extension >= edges[j]) & (extension < edges[j + 1])
        for j in range(len(edges) - 1)
    ]


ARC_HORIZON = 3
ARC_COVERAGE = 0.75
ARC_TRAIN_FRACTION = 0.70
ARC_MIN_TEST = 200


def _arc_out_of_sample(
    open_: np.ndarray,
    rel_vol: np.ndarray,
    readout: WaveReadout,
    in_leg: np.ndarray,
    snapshot: CalibrationSnapshot,
) -> dict[int, dict[str, float | int | str]]:
    """L-ARC acceptance on a time split: width from the past, coverage on the future."""
    n = len(open_)
    horizon = ARC_HORIZON
    cut = int(n * ARC_TRAIN_FRACTION)
    idx = np.arange(n)
    displacement = np.full(n, np.nan)
    displacement[: n - horizon] = open_[horizon:] - open_[: n - horizon]
    raw = displacement / readout.atr_c
    usable = in_leg & np.isfinite(raw)
    # the training displacement window must close before the cut
    train = usable & (idx + horizon < cut)
    test = usable & (idx >= cut)
    threshold = float(np.median(rel_vol[train])) if train.any() else float("nan")
    regime = (rel_vol >= threshold).astype(int)
    out: dict[int, dict[str, float | int | str]] = {}
    for r in (0, 1):
        tr = raw[train & (regime == r)]
        te = raw[test & (regime == r)]
        if len(tr) < 2 or len(te) == 0:
            out[r] = {"half_width": float("nan"), "realized_coverage": float("nan"),
                      "in_sample_coverage": float("nan"), "n_train": int(len(tr)),
                      "n_test": int(len(te)), "method": "time-split"}
            continue
        width = solve_half_width(tr, ARC_COVERAGE)
        full_width = corridor_half_width(snapshot, horizon=horizon, regime=r, coverage=ARC_COVERAGE)
        out[r] = {
            "half_width": width,
            "realized_coverage": float(np.mean(np.abs(te) <= width)),
            "in_sample_coverage": corridor_coverage(
                snapshot, half_width=full_width, horizon=horizon, regime=r),
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "method": f"time-split {ARC_TRAIN_FRACTION:.0%}/{1 - ARC_TRAIN_FRACTION:.0%}",
        }
    return out


def run_acceptance(
    open_: np.ndarray,
    tick_volume: np.ndarray,
    readout: WaveReadout,
    snapshot: CalibrationSnapshot,
) -> dict:
    """Full acceptance report. `passed` is the publish gate (contract §7 step 4)."""
    n = len(open_)
    rel_vol = causal_rel_vol(tick_volume)
    regime = (rel_vol >= snapshot.rel_vol_threshold).astype(int)
    in_leg = (
        (readout.age >= 1)
        & (readout.direction != 0)
        & np.isfinite(readout.atr_c)
        & (readout.atr_c > 0)
        & np.isfinite(rel_vol)
    )

    # ---- A1 martingale: worst |t| of mean(U_T) over T bins < 3.0
    a1 = {}
    worst_t = 0.0
    for horizon in snapshot.t_set:
        valid = in_leg.copy()
        valid[n - horizon:] = False
        displacement = np.full(n, np.nan)
        displacement[: n - horizon] = open_[horizon:] - open_[: n - horizon]
        u = (readout.direction * displacement / readout.atr_c)[valid]
        t_stat = float(u.mean() / (u.std(ddof=1) / math.sqrt(len(u)))) if len(u) > 2 else float("nan")
        a1[horizon] = {"mean": float(u.mean()), "t": t_stat, "n": int(len(u))}
        worst_t = max(worst_t, abs(t_stat))
    a1_pass = worst_t < 3.0

    # ---- A2 leptokurtosis (diagnostic, not a gate)
    u1 = snapshot.samples(1, 0)
    u1 = np.concatenate([u1, snapshot.samples(1, 1)])
    centred = u1 - u1.mean()
    excess_kurtosis = float((centred**4).mean() / (centred.std() ** 4) - 3.0)

    # ---- A3 thermostat: std ratio in [1.3, 3.0]
    sigma_0, sigma_1 = snapshot.sigma_by_regime
    ratio = sigma_1 / sigma_0 if sigma_0 > 0 else float("inf")
    a3_pass = 1.3 <= ratio <= 3.0

    # ---- L-DPF: MAE over the E x T grid, distributional < 2pp, gaussian < 3pp
    dpf_cells = []
    for horizon in snapshot.t_set:
        valid = in_leg.copy()
        valid[n - horizon:] = False
        displacement = np.full(n, np.nan)
        displacement[: n - horizon] = open_[horizon:] - open_[: n - horizon]
        # "Held" per the law's meaning: the wave does NOT retrace past its anchor,
        # i.e. U_T > -E(i)  <=>  d * (open[i+T] - P0(i)) > 0. The DPF prediction
        # 1 - F_T(-E) is exactly the probability of this event.
        u = readout.direction * displacement / readout.atr_c
        held = u > -readout.extension
        for r in (0, 1):
            base = valid & (regime == r)
            for mask_cell, e_lo, e_hi in zip(
                _cell_masks(readout.extension, E_EDGES), E_EDGES[:-1], E_EDGES[1:]
            ):
                cell = base & mask_cell & np.isfinite(readout.extension)
                count = int(cell.sum())
                if count < 50:
                    continue
                e_mid = float(readout.extension[cell].mean())
                empirical = float(held[cell].mean())
                dpf_cells.append(
                    {
                        "T": horizon,
                        "r": r,
                        "e_lo": e_lo,
                        "e_hi": e_hi,
                        "n": count,
                        "empirical": empirical,
                        "distributional": hold_probability(snapshot, e_mid, horizon, r),
                        "gaussian": hold_probability_gaussian(snapshot, e_mid, horizon, r),
                    }
                )
    dist_mae = float(np.mean([abs(c["distributional"] - c["empirical"]) for c in dpf_cells]))
    gauss_mae = float(np.mean([abs(c["gaussian"] - c["empirical"]) for c in dpf_cells]))
    dpf_pass = dist_mae < 0.02
    # The Gaussian slice is the contract's SMALL-SAMPLE fallback (n < N_MIN_DIST).
    # Its <3pp gate blocks publication only when some conditioned sample would
    # actually rely on it; with full F everywhere it is recorded as diagnostic.
    from .laws import N_MIN_DIST

    fallback_required = any(
        len(snapshot.samples(t, r)) < N_MIN_DIST for t in snapshot.t_set for r in (0, 1)
    )
    gauss_pass = (gauss_mae < 0.03) or not fallback_required

    # ---- L-THETA: hold probability non-increasing in T for E > 0 (0 violations)
    theta_violations = 0
    for r in (0, 1):
        for e in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
            probabilities = [hold_probability(snapshot, e, t, r) for t in snapshot.t_set]
            theta_violations += sum(
                1 for a, b in zip(probabilities, probabilities[1:]) if b > a + 1e-12
            )
    theta_pass = theta_violations == 0

    # ---- L-ARC: OUT-OF-SAMPLE coverage of the solved width in [0.65, 0.85]
    # Amended 2026-09-13 (contract §4 L-ARC). The width used to be solved on the
    # calibration sample and its coverage measured on the SAME sample — 0.75 by
    # construction, a gate that could not fail. Now: the width is solved on the first
    # ARC_TRAIN_FRACTION of bars (regime threshold also from that window, so nothing
    # from the future leaks in) and coverage is measured on the disjoint remainder.
    # The in-sample figure is kept in the report for comparison only.
    arc = _arc_out_of_sample(open_, rel_vol, readout, in_leg, snapshot)
    arc_pass = all(
        cell["n_test"] >= ARC_MIN_TEST and 0.65 <= cell["realized_coverage"] <= 0.85
        for cell in arc.values()
    )

    # ---- L-IOM/SM: hold rate at E == 0 within [0.45, 0.55] (readout-bug detector)
    anchor_bars = (readout.age == 0) & np.isfinite(readout.atr_c)
    coinflip: dict[str, object] = {"n": int(anchor_bars.sum())}
    coinflip_pass = True
    if int(anchor_bars.sum()) >= 200:
        horizon = 1
        displacement = np.full(n, np.nan)
        displacement[: n - horizon] = open_[horizon:] - open_[: n - horizon]
        forward_up = displacement > 0
        usable = anchor_bars.copy()
        usable[n - horizon:] = False
        rate = float(forward_up[usable].mean())
        coinflip = {"n": int(usable.sum()), "up_rate_t1": rate}
        coinflip_pass = 0.45 <= rate <= 0.55

    report = {
        "instrument": snapshot.instrument,
        "calibrated_at": snapshot.calibrated_at,
        "snapshot_sha256": snapshot.content_sha256,
        "n_in_leg_bars": snapshot.n_in_leg_bars,
        "axioms": {
            "A1_martingale": {"per_horizon": a1, "worst_abs_t": worst_t, "passed": a1_pass},
            "A2_excess_kurtosis": {"value": excess_kurtosis, "diagnostic_only": True},
            "A3_thermostat": {"ratio": ratio, "passed": a3_pass,
                              "flag": None if a3_pass else "thermostat_anomaly"},
            "A4_atr_scale": {"diagnostic_only": True},
        },
        "laws": {
            "L_DPF": {"cells": len(dpf_cells), "distributional_mae": dist_mae,
                      "gaussian_mae": gauss_mae, "distributional_passed": dpf_pass,
                      "gaussian_fallback_required": fallback_required,
                      "gaussian_passed": gauss_pass},
            "L_THETA": {"violations": theta_violations, "passed": theta_pass},
            "L_ARC": {"per_regime": arc, "passed": arc_pass},
            "L_IOM_SM": {**coinflip, "passed": coinflip_pass,
                         "note": "P(hold)=0.5 structural; NOT a predictive signal"},
        },
        "passed": bool(a1_pass and a3_pass and dpf_pass and gauss_pass
                       and theta_pass and arc_pass and coinflip_pass),
        "publish_allowed": False,
    }
    report["publish_allowed"] = report["passed"]
    return report
