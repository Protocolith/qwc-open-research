# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Calibration: measure the core object F once per instrument (contract §2, §7).

F_T^(r) is the empirical CDF of the projected displacement U_T conditioned on the
causal volume regime r; G_T^(r) is the CDF of the unprojected displacement (for
L-ARC). The snapshot is immutable: it stores the sorted samples themselves (the
empirical CDF *is* the data) plus the Gaussian-fallback sigmas and the regime
threshold, keyed by an integrity hash. No fitting anywhere.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from .readout import WaveReadout

REL_VOL_WINDOW = 14


def causal_rel_vol(tick_volume: np.ndarray, window: int = REL_VOL_WINDOW) -> np.ndarray:
    """rel_vol(i) = volume[i] / mean(volume[i-window:i]); NaN until enough history."""
    n = len(tick_volume)
    out = np.full(n, np.nan)
    volume = tick_volume.astype(float)
    cumulative = np.concatenate(([0.0], np.cumsum(volume)))
    for i in range(window, n):
        mean = (cumulative[i] - cumulative[i - window]) / window
        if mean > 0:
            out[i] = volume[i] / mean
    return out


@dataclass(frozen=True)
class CalibrationSnapshot:
    """Immutable measurement of F for one instrument (or composite)."""

    instrument: str
    calibrated_at: str                     # ISO date supplied by the caller
    t_set: tuple[int, ...]
    n_in_leg_bars: int
    rel_vol_threshold: float               # median rel_vol (regime boundary)
    sigma_by_regime: tuple[float, float]   # (sigma_0 low-vol, sigma_1 high-vol) of U_1
    # sorted U_T samples per (T, regime): {"T|r": sorted ndarray}
    projected_samples: dict[str, np.ndarray] = field(repr=False)
    # sorted unprojected displacement samples per (T, regime) for L-ARC
    unprojected_samples: dict[str, np.ndarray] = field(repr=False)
    content_sha256: str = ""

    def samples(self, horizon: int, regime: int) -> np.ndarray:
        return self.projected_samples[f"{horizon}|{regime}"]

    def unprojected(self, horizon: int, regime: int) -> np.ndarray:
        return self.unprojected_samples[f"{horizon}|{regime}"]


def _content_hash(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def measure_calibration(
    open_: np.ndarray,
    tick_volume: np.ndarray,
    readout: WaveReadout,
    *,
    instrument: str,
    calibrated_at: str,
    t_set: tuple[int, ...] = (1, 2, 3, 5, 8),
    min_in_leg_bars: int = 5000,
) -> CalibrationSnapshot:
    """The 'one measurement' of contract §7 (steps 1-3, 5).

    Only in-leg bars (age >= 1) with a defined readout and regime enter F.
    Raises if history is insufficient — never publishes a thin calibration.
    """
    readout.validate()
    n = len(open_)
    if len(tick_volume) != n:
        raise ValueError("tick_volume must align with the price series")
    rel_vol = causal_rel_vol(tick_volume)
    in_leg = (
        (readout.age >= 1)
        & (readout.direction != 0)
        & np.isfinite(readout.atr_c)
        & (readout.atr_c > 0)
        & np.isfinite(rel_vol)
    )
    if int(in_leg.sum()) < min_in_leg_bars:
        raise ValueError(
            f"calibration requires >= {min_in_leg_bars} in-leg bars, got {int(in_leg.sum())}"
        )
    threshold = float(np.median(rel_vol[in_leg]))
    regime = (rel_vol >= threshold).astype(int)

    projected: dict[str, np.ndarray] = {}
    unprojected: dict[str, np.ndarray] = {}
    for horizon in t_set:
        valid = in_leg.copy()
        valid[n - horizon:] = False
        displacement = np.full(n, np.nan)
        displacement[: n - horizon] = open_[horizon:] - open_[:n - horizon]
        u = readout.direction * displacement / readout.atr_c
        raw = displacement / readout.atr_c
        for r in (0, 1):
            mask = valid & (regime == r)
            projected[f"{horizon}|{r}"] = np.sort(u[mask])
            unprojected[f"{horizon}|{r}"] = np.sort(raw[mask])

    sigma = tuple(
        float(np.std(projected[f"1|{r}"], ddof=1)) if len(projected[f"1|{r}"]) > 1 else float("nan")
        for r in (0, 1)
    )
    digest = _content_hash(
        {
            "instrument": instrument,
            "calibrated_at": calibrated_at,
            "t_set": list(t_set),
            "threshold": threshold,
            "sigma": list(sigma),
            "counts": {key: len(value) for key, value in projected.items()},
            "moments": {
                key: [float(value.mean()), float(value.std(ddof=1))]
                for key, value in projected.items()
                if len(value) > 1
            },
        }
    )
    return CalibrationSnapshot(
        instrument=instrument,
        calibrated_at=calibrated_at,
        t_set=tuple(t_set),
        n_in_leg_bars=int(in_leg.sum()),
        rel_vol_threshold=threshold,
        sigma_by_regime=sigma,  # type: ignore[arg-type]
        projected_samples=projected,
        unprojected_samples=unprojected,
        content_sha256=digest,
    )
