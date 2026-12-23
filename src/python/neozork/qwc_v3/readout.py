# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Wave readout interface (contract §1) and the generic public block anchor.

The contract does NOT fix the segmentation algorithm — any readout publishing
(P0, A, d, ATR_c, E) satisfies it. This module ships the trivial, fully-disclosed
K-bar block anchor (proven at repo 1.71.0 to reproduce the laws) as the reference
readout; any other segmentation can be adapted to the same
interface without changing anything downstream.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WaveReadout:
    """Per-bar readout arrays; all aligned to the input series, NaN where undefined."""

    p0: np.ndarray        # anchor price of the current wave at bar i
    age: np.ndarray       # bars since anchor, A(i) >= 0 (int, -1 where undefined)
    direction: np.ndarray  # d(i) = sign(open[i] - P0(i)) in {-1, 0, +1}
    atr_c: np.ndarray     # confirmed ATR(14): bars < i only, no lookahead
    extension: np.ndarray  # E(i) = |open[i] - P0(i)| / ATR_c(i)

    def validate(self) -> None:
        n = len(self.p0)
        if not all(len(a) == n for a in (self.age, self.direction, self.atr_c, self.extension)):
            raise ValueError("readout arrays must be aligned")
        finite_e = self.extension[np.isfinite(self.extension)]
        if len(finite_e) and (finite_e < 0).any():
            raise ValueError("wave extension must be non-negative")
        defined = self.age >= 0
        if not defined.any():
            raise ValueError("readout defines no bars")


def atr_confirmed(high: np.ndarray, low: np.ndarray, close: np.ndarray, window: int = 14) -> np.ndarray:
    """ATR(window) using ONLY bars strictly before i (confirmed, no lookahead).

    true_range[j] = max(high-low, |high-prev_close|, |low-prev_close|); the value at
    bar i is the mean of true ranges over bars [i-window, i). NaN until enough history.
    """
    n = len(close)
    prev_close = np.concatenate(([np.nan], close[:-1]))
    true_range = np.nanmax(
        np.stack([high - low, np.abs(high - prev_close), np.abs(low - prev_close)]),
        axis=0,
    )
    atr = np.full(n, np.nan)
    if n <= window:
        return atr
    cumulative = np.concatenate(([0.0], np.nancumsum(true_range)))
    counts = np.concatenate(([0], np.cumsum(np.isfinite(true_range).astype(int))))
    for i in range(window + 1, n):
        lo, hi = i - window, i
        k = counts[hi] - counts[lo]
        if k == window:
            atr[i] = (cumulative[hi] - cumulative[lo]) / window
    return atr


def generic_block_readout(
    open_: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    *,
    block: int = 14,
    atr_window: int = 14,
) -> WaveReadout:
    """The ONE-parameter public anchor: non-overlapping blocks of `block` bars.

    Within each block: P0 = open at the block's first bar, age = position in block.
    Proven (repo 1.71.0, docs/research/qwc_v3_generic_public_anchor_2026-07-15) to
    reproduce the distributional laws of the private first-generation readout with modest
    precision loss and no qualitative change — the laws are physics, not the anchor.
    """
    n = len(open_)
    if not (len(high) == len(low) == len(close) == n):
        raise ValueError("OHLC arrays must be aligned")
    if block < 2:
        raise ValueError("block must be at least 2 bars")
    idx = np.arange(n)
    age = (idx % block).astype(int)
    anchor_idx = idx - age
    p0 = open_[anchor_idx].astype(float)
    atr = atr_confirmed(high, low, close, window=atr_window)
    delta = open_ - p0
    direction = np.sign(delta)
    with np.errstate(invalid="ignore", divide="ignore"):
        extension = np.abs(delta) / atr
    extension = np.where(np.isfinite(atr) & (atr > 0), extension, np.nan)
    readout = WaveReadout(
        p0=p0,
        age=age,
        direction=direction,
        atr_c=atr,
        extension=extension,
    )
    readout.validate()
    return readout
