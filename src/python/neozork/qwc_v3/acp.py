# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""ACP (axiom A4), the amplitude ceiling. The claimed precision was NOT REPRODUCED.

**Research-only.** Status ``NOT-REPRODUCED`` (`W1.2-ACP-vs-trivial.json`, 523 pooled points).

What was claimed. ACP was called the "main predictor", with a pullback precision of 0.74-0.96
(regime-dependent): as the amplitude extension approaches its ceiling, a pullback becomes more
likely. That figure had never been compared with anything.

What was measured. Precision **0.577** at a pullback base rate of **0.524** (lift +0.053) and
**AUC 0.496**: no ranking power. Against the best trivial feature (extension from the mean in
ATR units) the difference is +0.040, 95% CI [-0.077, +0.154], p = 0.53: not significant.

Why "not reproduced" and not "refuted". The original showcase does not define the event
precisely (which pullback, at which horizon, in which "favourable regime"). The figure
0.74-0.96 therefore cannot be rechecked, and that is a defect in itself. This module removes
the defect: the event is defined **before** measurement and identically for every feature.

* ACP state: wave extension E = |open - P0| / ATR from the readout.
* "Pullback" event: the open price ``horizon`` bars later has moved **against** the current
  wave direction.
* Points are taken with step ``horizon`` so that event windows do not overlap and the AUC
  p-value is not inflated by autocorrelation.
* The comparison uses an **equal alarm rate**; otherwise precision can be inflated simply by
  raising fewer alarms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .invariants import auc_pvalue, mann_whitney_auc
from .readout import WaveReadout

STATUS = "NOT-REPRODUCED"
RESEARCH_ONLY_NOTE = (
    "research-only: ACP precision 0.74-0.96 NOT REPRODUCED (W1.2: AUC 0.496, "
    "precision 0.577 vs base 0.524, no edge over trivial extension-z, p=0.53)"
)
DEFAULT_HORIZON = 3
DEFAULT_ALERT_RATE = 0.20
DEFAULT_TRIVIAL_WINDOW = 60


def pullback_events(open_: NDArray[np.float64], direction: NDArray[np.float64],
                    horizon: int = DEFAULT_HORIZON) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """(event, eligibility): a pullback against the wave direction over ``horizon`` bars."""
    op = np.asarray(open_, dtype=float)
    d = np.asarray(direction, dtype=float)
    n = len(op)
    move = np.full(n, np.nan)
    move[: n - horizon] = op[horizon:] - op[: n - horizon]
    valid = np.isfinite(move) & np.isfinite(d) & (d != 0) & (move != 0)
    event = np.zeros(n, dtype=bool)
    event[valid] = move[valid] * d[valid] < 0
    return event, valid


def extension_z(open_: NDArray[np.float64], window: int = DEFAULT_TRIVIAL_WINDOW
                ) -> NDArray[np.float64]:
    """Trivial competitor: |open - mean| in units of the mean |delta open| over the window."""
    op = np.asarray(open_, dtype=float)
    n = len(op)
    out = np.full(n, np.nan)
    if n <= window:
        return out
    c = np.concatenate(([0.0], np.cumsum(op)))
    ad = np.concatenate(([0.0], np.cumsum(np.abs(np.diff(op)))))
    i = np.arange(window, n)
    ma = (c[i + 1] - c[i + 1 - (window + 1)]) / (window + 1)
    atr = (ad[i] - ad[i - window]) / window + 1e-12
    out[window:] = np.abs(op[window:] - ma) / atr
    return out


def precision_at_rate(score: NDArray[np.float64], event: NDArray[np.bool_],
                      rate: float) -> float:
    s = np.asarray(score, dtype=float)
    y = np.asarray(event, dtype=bool)
    k = max(1, int(len(s) * rate))
    top = np.argsort(s, kind="mergesort")[::-1][:k]
    return float(np.mean(y[top]))


@dataclass(frozen=True)
class AcpEvaluation:
    n: int
    base_rate: float
    acp_precision: float
    acp_auc: float
    acp_auc_p: float
    trivial_precision: float
    trivial_auc: float
    #: ACP ranks pullbacks significantly better than chance (AUC > 0.5, p < 0.05).
    acp_has_ranking_power: bool | None
    status: str = STATUS
    note: str = RESEARCH_ONLY_NOTE


def evaluate(open_: NDArray[np.float64], readout: WaveReadout, *,
             horizon: int = DEFAULT_HORIZON, alert_rate: float = DEFAULT_ALERT_RATE,
             trivial_window: int = DEFAULT_TRIVIAL_WINDOW) -> AcpEvaluation:
    op = np.asarray(open_, dtype=float)
    event, valid = pullback_events(op, readout.direction, horizon)
    acp_score = np.asarray(readout.extension, dtype=float)
    triv = extension_z(op, trivial_window)
    valid &= np.isfinite(acp_score) & np.isfinite(triv)
    idx = np.flatnonzero(valid)
    idx = idx[:: max(1, horizon)]
    nan = float("nan")
    if len(idx) < 100:
        return AcpEvaluation(len(idx), nan, nan, nan, nan, nan, nan, None)
    y = event[idx]
    a, t = acp_score[idx], triv[idx]
    auc = mann_whitney_auc(a, y)
    p = auc_pvalue(auc, int(y.sum()), int((~y).sum()))
    power = bool(auc > 0.5 and p < 0.05) if np.isfinite(p) else None
    return AcpEvaluation(
        n=len(idx),
        base_rate=float(y.mean()),
        acp_precision=precision_at_rate(a, y, alert_rate),
        acp_auc=auc,
        acp_auc_p=p,
        trivial_precision=precision_at_rate(t, y, alert_rate),
        trivial_auc=mann_whitney_auc(t, y),
        acp_has_ranking_power=power,
    )
