# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""QWC v3 endpoints — Confidence-as-a-Service over the contract-v3 reference laws.

Black-box access to the theoretical layer ONLY (specs/qwc_math_contract_v3.md):
calibrated hold-probability term structure (L-DPF), information decay (L-THETA),
reversal corridor (L-ARC), regime diagnostics, and the cross-sectional rank
diagnostic (contract-tagged non-predictive). No trading rules, no direction calls:
axiom A1 (martingale) is part of the product's honesty, and responses carry it.

Fail-closed: if the instrument's calibration does not pass the contract acceptance
gates, no law outputs are returned (422 with the acceptance report instead).
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from neozork.qwc_v3.systemic import cojump_ratio, log_variance, loo_sigma
from neozork.qwc_v3 import (
    T_SET,
    compute_buffers,
    confidence_rank_diag,
    generic_block_readout,
    hold_probability,
    measure_calibration,
    run_acceptance,
)
from neozork.qwc_v3.laws import confidence_decay_rate, corridor_half_width, make_composite
from neozork.qwc_v3.store import list_instruments, load_snapshot, save_snapshot
from neozork.qwc_v3.diffusion import diffusion_class, diffusion_exponent
from neozork.qwc_v3.information import (directional_information, magnitude_information,
                                        multifractal_width, predictability_half_life,
                                        predictable_information)
from neozork.qwc_v3.entropy import entropy_production_rate, hill_tail_index
from neozork.qwc_v3.martingale import diagnose as martingale_diagnose
from neozork.qwc_v3.moments import (dagostino_skew_test, moment_exists,
                                    tail_asymmetry)
from neozork.qwc_v3.propagator import diagnose as propagator_diagnose
from neozork.qwc_v3.thermostat import diagnose_fdt, diagnose_thermo
from neozork.qwc_v3.dispersion import diagnose as dispersion_diagnose
from neozork.qwc_v3.invariants import boundary as invariant_boundary
from neozork.qwc_v3.acp import evaluate as acp_evaluate
from neozork.qwc_v3.conformal import diagnose as conformal_diagnose
from neozork.qwc_v3.state import diagnose as state_diagnose
from neozork.qwc_v3.pricing import (arbitrage_checks, greeks as compute_greeks,
    tail_dark_fraction,
    call as price_call,
    put as price_put,
    straddle as price_straddle,
    digital_call as price_digital,
    variance_strike,
    bs_call,
)
from neozork.qwc_v3.shift import distribution_drift, drift_zscore
from neozork.qwc_v3._numeric import pearson
from server.auth.middleware import require_api_key

router = APIRouter(prefix="/v3/qwc", tags=["v3"], dependencies=[Depends(require_api_key)])

MIN_BARS = 5000
MAX_BARS = 60_000


def _store_root() -> Path:
    """Directory of persisted calibration snapshots (configurable, defaults under CWD)."""
    return Path(os.environ.get("QWC_V3_CALIBRATION_ROOT", "var/qwc_v3_calibrations"))


@lru_cache(maxsize=64)
def _cached_snapshot(instrument: str, mtime_ns: int):
    """Load-and-cache a persisted snapshot; keyed by (instrument, file mtime) so a
    re-calibration invalidates the cache automatically."""
    return load_snapshot(_store_root(), instrument)


def _load_cached(instrument: str):
    meta = _store_root() / instrument.replace("/", "_") / "meta.json"
    try:
        mtime_ns = meta.stat().st_mtime_ns
    except OSError:
        mtime_ns = 0
    return _cached_snapshot(instrument, mtime_ns)

_NON_PREDICTIVE_NOTE = (
    "QWC v3 publishes calibrated probabilities and risk geometry only. "
    "Axiom A1 (martingale) is measured, not assumed: these outputs are NOT "
    "directional trading signals and must not be interpreted as such."
)


class OhlcvSeries(BaseModel):
    open: list[float] = Field(min_length=MIN_BARS, max_length=MAX_BARS)
    high: list[float] = Field(min_length=MIN_BARS, max_length=MAX_BARS)
    low: list[float] = Field(min_length=MIN_BARS, max_length=MAX_BARS)
    close: list[float] = Field(min_length=MIN_BARS, max_length=MAX_BARS)
    tick_volume: list[float] = Field(min_length=MIN_BARS, max_length=MAX_BARS)


class ConfidenceRequest(BaseModel):
    instrument: str = Field(min_length=1, max_length=64)
    calibrated_at: str = Field(min_length=8, max_length=32, description="ISO date of the data snapshot")
    ohlcv: OhlcvSeries


class TermStructurePoint(BaseModel):
    horizon_bars: int
    hold_probability: float


class ConfidenceResponse(BaseModel):
    instrument: str
    snapshot_sha256: str
    acceptance_passed: bool
    bar_published: bool
    wave_extension: float | None
    wave_direction: int | None
    volume_regime: int | None
    hold_probability_term_structure: list[TermStructurePoint]
    confidence_decay_rate: float | None
    corridor_low: float | None
    corridor_high: float | None
    local_sigma: float | None
    # ACP (A4): research-only, NOT-REPRODUCED. The claimed precision 0.74-0.96 does not
    # reproduce (W1.2: AUC 0.496). The "pullback" event is defined explicitly here, so these
    # fields allow the claim to be rechecked on any series.
    acp_n: int | None = None
    acp_base_rate: float | None = None
    acp_precision_at_20pct: float | None = None
    acp_auc: float | None = None
    acp_auc_pvalue: float | None = None
    acp_trivial_precision_at_20pct: float | None = None
    acp_trivial_auc: float | None = None
    acp_has_ranking_power: bool | None = None
    acp_status: str | None = None
    # STATE/L2: a consequence of A1 and linear variance, not an independent law. The ratio
    # R = sum W1*W2 / sum W1^2 inside a segment equals 1 for any martingale; > 1 is momentum,
    # < 1 is reversion. The key is a pair of ages "A1-A2".
    state_lamperti_ratio: dict[str, float] = Field(default_factory=dict)
    state_lamperti_consistent: bool | None = None
    state_deviation: str | None = None
    state_status: str | None = None
    non_predictive_note: str


class CalibrateRequest(ConfidenceRequest):
    pass


class CalibrateResponse(BaseModel):
    instrument: str
    snapshot_sha256: str
    n_in_leg_bars: int
    acceptance: dict[str, Any]
    publish_allowed: bool
    persisted: bool
    non_predictive_note: str


class RankRequest(BaseModel):
    hold_probabilities: dict[str, float] = Field(min_length=2, max_length=200)


class RankResponse(BaseModel):
    ranks: dict[str, int]
    non_predictive: bool
    contract_note: str


class InstrumentSummary(BaseModel):
    instrument: str
    calibrated_at: str
    n_in_leg_bars: int
    publish_allowed: bool
    snapshot_sha256: str


class HoldQuery(BaseModel):
    instrument: str = Field(min_length=1, max_length=64)
    extension: float = Field(ge=0.0, le=20.0, description="wave extension E in ATR units")
    regime: int = Field(ge=0, le=1, description="0 low-vol, 1 high-vol")


class HoldResponse(BaseModel):
    instrument: str
    snapshot_sha256: str
    calibrated_at: str
    extension: float
    regime: int
    hold_probability_term_structure: list[TermStructurePoint]
    confidence_decay_rate: float
    corridor_half_width_atr: float
    non_predictive_note: str


class PriceRequest(ConfidenceRequest):
    horizon_bars: int = Field(ge=1, le=64, description="pricing horizon T in bars (must be in the calibrated t_set)")
    regime: int = Field(ge=0, le=1, description="0 low-vol, 1 high-vol")
    spot: float = Field(gt=0.0, description="current price S0")
    strike: float | None = Field(default=None, gt=0.0, description="option strike; defaults to spot (ATM)")
    kind: str = Field(default="call", pattern="^(call|put|straddle)$")
    bars_per_year: float = Field(default=8760.0, gt=0.0, description="bars per year for annualising vol (1h=8760)")


class PriceResponse(BaseModel):
    instrument: str
    snapshot_sha256: str
    kind: str
    horizon_bars: int
    regime: int
    spot: float
    strike: float
    price_measured_F: float
    price_black_scholes: float
    smile_ratio: float                 # measured / BS ; <1 ATM cheaper, >1 wings richer
    fair_vol_annual_pct: float         # variance-swap strike (annualised %)
    prob_above_strike: float           # risk-neutral P(S_T > strike), a functional of F
    martingale_enforced: bool
    # L-ARB: absence of arbitrage is a CORRECTNESS CONDITION, not an advantage. The Brownian
    # control gives the same zeros. A failure would mean a risk-free profit on our own model.
    put_call_parity_error: float | None = None
    min_butterfly: float | None = None
    arbitrage_free: bool | None = None
    # L-GREEK: sensitivities under the measured F. Agreement with Black-Scholes in the
    # Gaussian limit is also a correctness check; the smile is the substantive part.
    delta: float | None = None
    gamma: float | None = None
    vega: float | None = None
    theta: float | None = None
    delta_black_scholes: float | None = None
    non_predictive_note: str


class SystemicRequest(BaseModel):
    """C (dependence pillar): submit an ALIGNED panel of return series (each inner list is one
    asset's returns, all equal length). Measures coupling the correlation matrix is blind to."""
    panel: list[list[float]] = Field(min_length=2, max_length=200)
    names: list[str] | None = None
    tail_q: float = Field(default=0.05, gt=0.0, lt=0.5)
    jump_k: float = Field(default=4.0, gt=1.0, le=10.0)


class SystemicResponse(BaseModel):
    n_series: int
    n_obs: int
    linear_corr_median: float
    clock_synchrony_median: float        # corr of log local-vol (coupled business time)
    cojump_ratio_median: float           # x independence (>1 => simultaneous jumps)
    tail_dependence_lambda: float        # P(both in worst tail_q); Gaussian-copula => ~0
    gaussian_copula_lambda: float        # 0.0 reference (what correlation sees)
    non_predictive_note: str


def _arrays(series: OhlcvSeries) -> dict[str, np.ndarray]:
    lengths = {len(series.open), len(series.high), len(series.low), len(series.close), len(series.tick_volume)}
    if len(lengths) != 1:
        raise HTTPException(status_code=400, detail="OHLCV arrays must be equally long")
    out = {
        "open": np.asarray(series.open, dtype=float),
        "high": np.asarray(series.high, dtype=float),
        "low": np.asarray(series.low, dtype=float),
        "close": np.asarray(series.close, dtype=float),
        "tick_volume": np.asarray(series.tick_volume, dtype=float),
    }
    for name in ("open", "high", "low", "close"):
        values = out[name]
        if not np.isfinite(values).all() or (values <= 0).any():
            raise HTTPException(status_code=400, detail=f"{name} must be finite and positive")
    if not np.isfinite(out["tick_volume"]).all() or (out["tick_volume"] < 0).any():
        raise HTTPException(status_code=400, detail="tick_volume must be finite and non-negative")
    return out


def _calibrate(request: ConfidenceRequest):
    data = _arrays(request.ohlcv)
    readout = generic_block_readout(data["open"], data["high"], data["low"], data["close"])
    try:
        snapshot = measure_calibration(
            data["open"], data["tick_volume"], readout,
            instrument=request.instrument,
            calibrated_at=request.calibrated_at,
            t_set=T_SET,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    # Acceptance itself can hit a series it cannot describe (e.g. a regime with no measured
    # dispersion — a constant-volatility control does exactly this). That is a legitimate
    # refusal, so it must surface as a clean 422, never a 500. Found by the blind-test
    # runner on its Brownian control, 2026-08-08.
    try:
        report = run_acceptance(data["open"], data["tick_volume"], readout, snapshot)
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail={"reason": "state is not describable on this series; acceptance withheld "
                              "(fail-closed by design, not an error)",
                    "cause": str(error)},
        ) from error
    return data, readout, snapshot, report


@router.post("/calibrate", response_model=CalibrateResponse)
async def calibrate(request: CalibrateRequest) -> CalibrateResponse:
    """Run the contract §7 'one measurement' + full acceptance, and PERSIST the
    snapshot so later /hold queries serve fast without re-measuring F. This is the
    (rare, expensive) write of the Confidence-as-a-Service model."""
    _, _, snapshot, report = _calibrate(request)
    persisted = False
    if report["publish_allowed"]:
        save_snapshot(_store_root(), snapshot, report)
        _cached_snapshot.cache_clear()
        persisted = True
    return CalibrateResponse(
        instrument=snapshot.instrument,
        snapshot_sha256=snapshot.content_sha256,
        n_in_leg_bars=snapshot.n_in_leg_bars,
        acceptance=report,
        publish_allowed=report["publish_allowed"],
        persisted=persisted,
        non_predictive_note=_NON_PREDICTIVE_NOTE,
    )


@router.get("/instruments", response_model=list[InstrumentSummary])
async def instruments() -> list[InstrumentSummary]:
    """List every instrument with a persisted, acceptance-passing calibration."""
    return [InstrumentSummary(**row) for row in list_instruments(_store_root())]


@router.post("/price", response_model=PriceResponse)
async def price(request: PriceRequest) -> PriceResponse:
    """L-PRICE (contract §4): fair value of a European option as a *linear functional of the
    measured F* — no Black-Scholes, no Gaussian, no fitting. Martingale re-centring enforces
    E[S_T]=S0 so put-call parity holds exactly (arbitrage-free). The Black-Scholes number is
    returned ONLY as a comparison baseline; `smile_ratio` = measured/BS exposes the volatility
    smile the Gaussian model misses. Fail-closed: prices only a calibration that passes §7."""
    data, readout, snapshot, report = _calibrate(request)
    if not report["publish_allowed"]:
        raise HTTPException(status_code=422, detail="calibration failed acceptance (§7) — pricing withheld (fail-closed)")
    if request.horizon_bars not in set(T_SET):
        raise HTTPException(status_code=400, detail=f"horizon_bars must be one of the calibrated t_set {list(T_SET)}")

    atr = np.asarray(readout.atr_c, dtype=float)
    close = data["close"]
    finite = np.isfinite(atr) & (atr > 0)
    if not finite.any():
        raise HTTPException(status_code=422, detail="no valid ATR to derive the return scale kappa")
    last = np.where(finite)[0][-1]
    kappa = float(atr[last] / close[last])            # measured return scale = ATR/price
    strike = float(request.strike) if request.strike is not None else float(request.spot)
    h, r, s0 = request.horizon_bars, request.regime, float(request.spot)

    try:
        if request.kind == "call":
            measured = price_call(snapshot, horizon=h, regime=r, kappa=kappa, spot=s0, strike=strike)
        elif request.kind == "put":
            measured = price_put(snapshot, horizon=h, regime=r, kappa=kappa, spot=s0, strike=strike)
        else:
            measured = price_straddle(snapshot, horizon=h, regime=r, kappa=kappa, spot=s0, strike=strike)
        prob_above = price_digital(snapshot, horizon=h, regime=r, kappa=kappa, spot=s0, strike=strike)
        vol_ann = variance_strike(snapshot, horizon=h, regime=r, kappa=kappa, bars_per_year=request.bars_per_year)
    except Exception as error:  # noqa: BLE001 - surface any pricing failure as 422
        raise HTTPException(status_code=422, detail=f"pricing failed: {error}") from error

    # Black-Scholes baseline (comparison only): same annualised vol, put via parity (no rates)
    t_years = h / request.bars_per_year
    sigma_ann = vol_ann / 100.0
    bs_c = bs_call(s0, strike, sigma_ann, t_years)
    bs_p = bs_c - (s0 - strike)                        # put-call parity, disc=1
    bs = {"call": bs_c, "put": bs_p, "straddle": bs_c + bs_p}[request.kind]
    smile = float(measured / bs) if bs > 1e-12 else float("nan")

    # L-ARB and L-GREEK use the same snapshot and parameters. An error here must not break
    # the price itself: the laws are diagnostics, so they degrade softly to None.
    def rnd(v, k=8):
        return round(float(v), k) if v is not None and np.isfinite(v) else None

    try:
        arb = arbitrage_checks(snapshot, horizon=h, regime=r, kappa=kappa, spot=s0)
    except Exception:  # noqa: BLE001
        arb = None
    try:
        gk = compute_greeks(snapshot, horizon=h, regime=r, kappa=kappa, spot=s0,
                            strike=strike, sigma_ann=sigma_ann,
                            bars_per_year=request.bars_per_year)
    except Exception:  # noqa: BLE001
        gk = None

    return PriceResponse(
        instrument=snapshot.instrument,
        snapshot_sha256=snapshot.content_sha256,
        kind=request.kind, horizon_bars=h, regime=r, spot=s0, strike=strike,
        price_measured_F=round(float(measured), 8),
        price_black_scholes=round(float(bs), 8),
        smile_ratio=round(smile, 5),
        fair_vol_annual_pct=round(float(vol_ann), 4),
        prob_above_strike=round(float(prob_above), 5),
        martingale_enforced=True,
        put_call_parity_error=rnd(arb.put_call_parity_error) if arb else None,
        min_butterfly=rnd(arb.min_butterfly) if arb else None,
        arbitrage_free=arb.arbitrage_free if arb else None,
        delta=rnd(gk.delta, 6) if gk else None,
        gamma=rnd(gk.gamma, 6) if gk else None,
        vega=rnd(gk.vega, 6) if gk else None,
        theta=rnd(gk.theta, 6) if gk else None,
        delta_black_scholes=rnd(gk.bs_delta, 6) if gk else None,
        non_predictive_note=_NON_PREDICTIVE_NOTE,
    )


@router.post("/systemic", response_model=SystemicResponse)
async def systemic(request: SystemicRequest) -> SystemicResponse:
    """C (the dependence pillar): measure coupling a correlation matrix is BLIND to —
    business-time-clock synchrony, co-jumps, and lower-tail dependence (crashes-together).
    Gaussian-copula tail-dependence is 0; a heavy joint tail is the systemic risk. Pure
    functional of the submitted aligned panel; non-predictive of direction (A1)."""
    P = [np.asarray(row, dtype=float) for row in request.panel]
    m = len(P[0])
    if m < 500:
        raise HTTPException(status_code=400, detail="each series needs >= 500 aligned observations")
    if any(len(r) != m for r in P) or any(not np.isfinite(r).all() for r in P):
        raise HTTPException(status_code=400, detail="all series must be equal-length and finite")
    q, k = request.tail_q, request.jump_k
    sig = [loo_sigma(r) for r in P]
    logv = [log_variance(s) for s in sig]
    lin, clock, cj, td = [], [], [], []
    n = len(P)
    for i in range(n):
        for j in range(i + 1, n):
            # not np.corrcoef: BLAS is not bitwise reproducible; the C++ server computes it the same way
            lin.append(pearson(P[i], P[j]))
            clock.append(pearson(logv[i], logv[j]))
            cj_ij = cojump_ratio(P[i], P[j], sig[i], sig[j], k)
            if cj_ij is not None:
                cj.append(cj_ij)
            li = P[i] < np.quantile(P[i], q); lj = P[j] < np.quantile(P[j], q)
            if li.sum():
                td.append(float((li & lj).sum() / li.sum()))

    def med(v):
        return float(np.median(v)) if v else float("nan")
    return SystemicResponse(
        n_series=n, n_obs=m,
        linear_corr_median=round(med(lin), 4),
        clock_synchrony_median=round(med(clock), 4),
        cojump_ratio_median=round(med(cj), 3),
        tail_dependence_lambda=round(med(td), 4),
        gaussian_copula_lambda=0.0,
        non_predictive_note=_NON_PREDICTIVE_NOTE,
    )


@router.post("/hold", response_model=HoldResponse)
async def hold(query: HoldQuery) -> HoldResponse:
    """Fast law query against a PERSISTED calibration — the frequent, cheap read.

    No price series, no re-measurement: given (E, regime) it returns the DPF term
    structure, decay, and corridor width from the stored F. Calibrate the
    instrument first via /calibrate."""
    try:
        snapshot, meta = _load_cached(query.instrument)
    except FileNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    if not meta.get("publish_allowed", False):
        raise HTTPException(status_code=422, detail="stored calibration did not pass acceptance")
    term = [
        TermStructurePoint(
            horizon_bars=t,
            hold_probability=hold_probability(snapshot, query.extension, t, query.regime),
        )
        for t in snapshot.t_set
    ]
    return HoldResponse(
        instrument=snapshot.instrument,
        snapshot_sha256=snapshot.content_sha256,
        calibrated_at=snapshot.calibrated_at,
        extension=query.extension,
        regime=query.regime,
        hold_probability_term_structure=term,
        confidence_decay_rate=confidence_decay_rate(
            snapshot, query.extension, snapshot.t_set[0], query.regime
        ),
        corridor_half_width_atr=corridor_half_width(
            snapshot, horizon=3, regime=query.regime, coverage=0.75
        ),
        non_predictive_note=_NON_PREDICTIVE_NOTE,
    )


@router.post("/confidence", response_model=ConfidenceResponse)
async def confidence(request: ConfidenceRequest) -> ConfidenceResponse:
    """Last-bar calibrated buffers: DPF term structure, decay, corridor, regime.

    Fail-closed per contract: acceptance failure returns 422 with the report."""
    data, readout, snapshot, report = _calibrate(request)
    if not report["publish_allowed"]:
        raise HTTPException(
            status_code=422,
            detail={"reason": "contract acceptance failed; buffers are not publishable",
                    "acceptance": report},
        )
    # Fail-closed must stay CLEAN: a series the state model cannot describe (e.g. a regime
    # with no measured dispersion, as on a degenerate or constant-volatility control) is a
    # legitimate refusal — 422 with a reason — not a 500. Found by the blind-test runner
    # (scripts/ops/qwc_blind_test.py) on its Brownian control, 2026-08-08.
    try:
        buffers = compute_buffers(
            data["open"], data["tick_volume"], readout, snapshot, acceptance_passed=True
        )
    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail={"reason": "state is not describable on this series; buffers withheld "
                              "(fail-closed by design, not an error)",
                    "cause": str(error)},
        ) from error
    i = len(data["open"]) - 1

    def scalar(name: str) -> float | None:
        value = float(buffers[name][i])
        return value if math.isfinite(value) else None

    published = scalar(f"hold_probability_t{T_SET[0]}") is not None
    term = [
        TermStructurePoint(horizon_bars=t, hold_probability=float(buffers[f"hold_probability_t{t}"][i]))
        for t in T_SET
    ] if published else []
    direction = scalar("wave_direction")
    regime = scalar("volume_regime")
    try:
        acp = acp_evaluate(data["open"], readout)
    except ValueError:
        acp = None
    try:
        state = state_diagnose(data["open"], readout)
    except ValueError:
        state = None

    def fin(v: float | None, k: int = 4) -> float | None:
        return round(float(v), k) if v is not None and math.isfinite(v) else None

    return ConfidenceResponse(
        instrument=snapshot.instrument,
        snapshot_sha256=snapshot.content_sha256,
        acceptance_passed=True,
        bar_published=published,
        wave_extension=scalar("wave_extension"),
        wave_direction=int(direction) if direction is not None else None,
        volume_regime=int(regime) if regime is not None else None,
        hold_probability_term_structure=term,
        confidence_decay_rate=scalar("confidence_decay_rate"),
        corridor_low=scalar("corridor_low"),
        corridor_high=scalar("corridor_high"),
        local_sigma=scalar("local_sigma"),
        acp_n=acp.n if acp else None,
        acp_base_rate=fin(acp.base_rate) if acp else None,
        acp_precision_at_20pct=fin(acp.acp_precision) if acp else None,
        acp_auc=fin(acp.acp_auc) if acp else None,
        acp_auc_pvalue=fin(acp.acp_auc_p, 6) if acp else None,
        acp_trivial_precision_at_20pct=fin(acp.trivial_precision) if acp else None,
        acp_trivial_auc=fin(acp.trivial_auc) if acp else None,
        acp_has_ranking_power=acp.acp_has_ranking_power if acp else None,
        acp_status=f"{acp.status}: {acp.note}" if acp else None,
        state_lamperti_ratio={f"{c.a1}-{c.a2}": round(c.ratio, 4) for c in state.pairs
                              if math.isfinite(c.ratio)} if state else {},
        state_lamperti_consistent=state.lamperti_consistent if state else None,
        state_deviation=state.deviation if state else None,
        state_status=state.status if state else None,
        non_predictive_note=_NON_PREDICTIVE_NOTE,
    )


@router.post("/rank", response_model=RankResponse)
async def rank(request: RankRequest) -> RankResponse:
    """Cross-sectional confidence rank — DIAGNOSTIC ONLY (contract-forbidden as a
    return predictor; the tag in the response is normative, not decorative)."""
    for name, value in request.hold_probabilities.items():
        if not 0.0 <= value <= 1.0:
            raise HTTPException(status_code=400, detail=f"hold probability out of range: {name}")
    diag = confidence_rank_diag(request.hold_probabilities)
    return RankResponse(
        ranks=diag["ranks"],  # type: ignore[arg-type]
        non_predictive=True,
        contract_note=str(diag["contract_note"]),
    )


# --------------------------------------------------------------------------------------
# /diagnostics — the proven F-law extensions on ANY submitted series (no calibration store
# needed). Direction stays a martingale; these are structure / predictability / tail-risk
# diagnostics (L-DIFF, L-INFO, L-ENTROPY, L-EVT, L-MFRAC, dark-fraction, L-SHIFT).
# --------------------------------------------------------------------------------------
class DiagnosticsRequest(BaseModel):
    values: list[float] = Field(min_length=2000, max_length=200000,
                                description="a scalar time series (price level or any telemetry)")
    is_price: bool = Field(default=True, description="if true, analyse log-returns of the level")


class DiagnosticsResponse(BaseModel):
    n: int
    diffusion_exponent_H: float | None
    diffusion_class: str
    predictable_information_bits: float | None
    # L-INFO, correction of 2026-09-13: the total number of bits includes volatility
    # clustering (about 0.036 for a GARCH martingale, as for crypto at 1h). The ceiling for a
    # DIRECTIONAL bet is directional_information_bits.
    directional_information_bits: float | None
    magnitude_information_bits: float | None
    predictability_half_life_bars: int | None
    entropy_production_rate: float | None
    tail_index_alpha: float | None
    tail_dark_fraction: float | None
    extreme_ratio_vs_gaussian: float | None
    multifractal_width: float | None
    current_drift_zscore: float | None
    # L-MART (axiom A1). Three tests, not one: the t-statistic catches drift; the variance
    # ratio and Ljung-Box catch predictability. The verdict uses a Bonferroni correction; without
    # it three tests at 0.05 would reject pure Brownian motion in about 14 % of cases.
    martingale_mean_t: float | None
    martingale_variance_ratio: float | None
    martingale_ljung_box_p: float | None
    consistent_with_martingale: bool | None
    martingale_rejected_by: list[str]
    # L-SKEW (proven-per-asset) and L-TAIL (proven-conditional). Both laws are conditional:
    # skewness is significant almost everywhere but its sign differs by asset; tail asymmetry was
    # found in only about 22 % of series. The fields describe THIS series only.
    skewness: float | None
    skewness_pvalue: float | None
    #: Does the third moment exist? For a tail index alpha <= 3 there is NO theoretical
    #: skewness, while the sample value is still computed and grows with the sample size. Without
    #: this flag such noise would look like a result.
    skewness_meaningful: bool | None
    tail_alpha_left: float | None
    tail_alpha_right: float | None
    tail_asymmetric: bool | None
    # L-SCHR: character of the generator. Slope 2.00 is the Gaussian heat kernel; below it
    # the generator is non-local. The verdict requires BOTH signs: sub-quadratic behaviour and
    # flow to a Gaussian.
    char_exponent_slope: float | None
    heat_kernel_rejected: bool | None
    # L-THERM: zeta(2) about 1 means variance is linear in time and the Einstein relation
    # holds. An anomaly, if any, lives in the HIGHER moments (concavity of zeta).
    zeta_2: float | None
    zeta_4: float | None
    einstein_second_order: bool | None
    higher_moments_anomalous: bool | None
    # L-FDT: response to a shock against the system's own fluctuations.
    fdt_response_acf_correlation: float | None
    # L-DISP: two claims with DIFFERENT status. Clustering of dispersion is proven. The
    # forecast from it is at PARITY: on a panel of 37 series there is no advantage over HAR-RV, and
    # a plain EWMA beats both. The fields describe THIS series; forecast_edge_status carries the
    # panel verdict.
    volatility_clustering_q: float | None
    volatility_clustering_p: float | None
    volatility_clustered: bool | None
    variance_forecast_qlike: dict[str, float]
    variance_forecast_best_model: str | None
    variance_forecast_ldisp_beats_all: bool | None
    variance_forecast_edge_status: str
    # L-IOM (A2) and L-SM (A3): an HONEST BOUNDARY. The law says that the invariant carries
    # NO information about the next increment; an AUC near 0.5 SUPPORTS it. The threshold is an
    # effect size, |AUC-0.5| < 0.03, not significance.
    invariant_direction_auc: float | None
    invariant_magnitude_auc: float | None
    invariant_boundary_holds: bool | None
    invariant_status: str
    # L-CONFORMAL: the coverage guarantee is a CORRECTNESS property, not an advantage (in
    # efficiency the corridor only equalled EWMA). The split guarantee needs exchangeability and
    # honestly fails on non-stationary series; the adaptive method (ACI) keeps the long-run rate
    # under any dependence. Dictionary keys are horizons in bars; increments do not overlap.
    conformal_target: float
    conformal_split_coverage: dict[str, float | None]
    conformal_split_consistent: bool | None
    conformal_aci_coverage: dict[str, float | None]
    conformal_aci_bound_satisfied: bool | None
    conformal_status: str
    non_predictive_note: str


@router.post("/diagnostics", response_model=DiagnosticsResponse)
async def diagnostics(req: DiagnosticsRequest) -> DiagnosticsResponse:
    x = np.asarray(req.values, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2000:
        raise HTTPException(status_code=400, detail="need >= 2000 finite points")
    if req.is_price:
        if np.any(x <= 0):
            raise HTTPException(status_code=400, detail="price series must be positive for log-returns")
        level = np.log(x)
    else:
        level = x
    r = np.diff(level)
    H = diffusion_exponent(level)
    df = tail_dark_fraction(r)
    try:
        _, dr = distribution_drift(level, window=min(400, len(r) // 5), step=max(20, len(r) // 60))
        cur_z = float(drift_zscore(dr)[-1]) if len(dr) else None
    except Exception:
        cur_z = None

    mart = martingale_diagnose(level)
    skew_b1, _, skew_p = dagostino_skew_test(r)
    # 200 bootstrap repeats are a compromise: the interval is already stable and the endpoint
    # stays interactive.
    tail = tail_asymmetry(r, n_boot=200)
    prop = propagator_diagnose(r, horizons=(1, 4, 16, 64))
    thermo = diagnose_thermo(r)
    fdt = diagnose_fdt(r)
    disp = dispersion_diagnose(r)
    inv = invariant_boundary(r)
    conf = conformal_diagnose(level)
    aci_flags = [a.bound_satisfied for a in conf.adaptive if a.bound_satisfied is not None]

    def rnd(v, k=4):
        return round(float(v), k) if v is not None and np.isfinite(v) else None

    return DiagnosticsResponse(
        n=int(len(x)),
        diffusion_exponent_H=rnd(H, 3),
        diffusion_class=diffusion_class(H) if H is not None else "undetermined",
        predictable_information_bits=rnd(predictable_information(r, 1)),
        directional_information_bits=rnd(directional_information(r, 1)),
        magnitude_information_bits=rnd(magnitude_information(r, 1)),
        predictability_half_life_bars=predictability_half_life(r),
        entropy_production_rate=rnd(entropy_production_rate(level), 3),
        tail_index_alpha=rnd(hill_tail_index(r), 2),
        tail_dark_fraction=rnd(df.get("dark_fraction")),
        extreme_ratio_vs_gaussian=rnd(df.get("extreme_ratio"), 2),
        multifractal_width=rnd(multifractal_width(level), 3),
        current_drift_zscore=rnd(cur_z, 2),
        martingale_mean_t=rnd(mart.mean_t, 2),
        martingale_variance_ratio=rnd(mart.variance_ratio_q2, 3),
        martingale_ljung_box_p=rnd(mart.ljung_box_p, 4),
        consistent_with_martingale=mart.consistent_with_martingale,
        martingale_rejected_by=list(mart.rejected_by),
        skewness=rnd(skew_b1, 4),
        skewness_pvalue=rnd(skew_p, 6),
        skewness_meaningful=moment_exists(rnd(hill_tail_index(r), 2), 3),
        tail_alpha_left=rnd(tail.alpha_left, 2),
        tail_alpha_right=rnd(tail.alpha_right, 2),
        tail_asymmetric=tail.asymmetric,
        char_exponent_slope=rnd(prop.char_exponent_slope, 3),
        heat_kernel_rejected=prop.heat_kernel_rejected,
        zeta_2=rnd(thermo.zeta.get(2.0), 3),
        zeta_4=rnd(thermo.zeta.get(4.0), 3),
        einstein_second_order=thermo.einstein_second_order,
        higher_moments_anomalous=thermo.concave,
        fdt_response_acf_correlation=rnd(fdt.response_acf_correlation, 3),
        volatility_clustering_q=rnd(disp.clustering_q, 1),
        volatility_clustering_p=rnd(disp.clustering_p, 6),
        volatility_clustered=disp.clustered,
        variance_forecast_qlike={k: round(v, 4) for k, v in disp.forecast.qlike.items()},
        variance_forecast_best_model=disp.forecast.best_model,
        variance_forecast_ldisp_beats_all=disp.forecast.ldisp_beats_all,
        variance_forecast_edge_status=disp.forecast_edge_status,
        invariant_direction_auc=rnd(inv.direction_auc, 4),
        invariant_magnitude_auc=rnd(inv.magnitude_auc, 4),
        invariant_boundary_holds=inv.boundary_holds,
        invariant_status=inv.status,
        conformal_target=conf.split[0].target,
        conformal_split_coverage={str(c.horizon): rnd(c.coverage, 4) for c in conf.split},
        conformal_split_consistent=conf.split_consistent,
        conformal_aci_coverage={str(a.horizon): rnd(a.coverage, 4) for a in conf.adaptive},
        conformal_aci_bound_satisfied=all(aci_flags) if aci_flags else None,
        conformal_status=f"{conf.status}; efficiency: {conf.efficiency_status}",
        non_predictive_note=_NON_PREDICTIVE_NOTE,
    )


# --------------------------------------------------------------------------------------
# /composite — L-CLOSE. A market-neutral basket or spread inherits the measured law F
# of its legs. Proven via pillar C (L-CLOSE-viaC, n=26303): the real basket stays heavy
# (df 2.62 vs single leg 2.44); destroy the dependence by shuffling and it thins to
# df 7.3. In other words, diversification does NOT cut tail risk — the dependence is
# what keeps the basket heavy, and shuffling is the control that proves it.
# --------------------------------------------------------------------------------------
class CompositeRequest(BaseModel):
    legs: dict[str, list[float]] = Field(
        description="open-price series per leg, aligned to a common calendar")
    weights: dict[str, float] = Field(
        description="leg weights; must sum to zero (market-neutral) per contract §4")
    diagnostics: bool = Field(
        default=True,
        description="also run the F-law diagnostics on the composite and on each leg")


class CompositeResponse(BaseModel):
    n: int
    legs: list[str]
    composite: list[float] = Field(
        description="S(i) = 100 * sum_k w_k * ln(open_k(i)); usable verbatim as `open_`")
    #: Tail indices of the composite and its legs: the quantities the law is about.
    composite_tail_index_alpha: float | None
    leg_tail_index_alpha: dict[str, float | None]
    #: Mechanism control: shuffle the legs independently, which destroys the dependence. If
    #: the composite is heavy BECAUSE of dependence, the shuffled one becomes thinner.
    shuffled_tail_index_alpha: float | None
    tail_survives_aggregation: bool | None = Field(
        default=None,
        description="true when the composite tail stays as heavy as the heaviest leg")
    non_predictive_note: str


@router.post("/composite", response_model=CompositeResponse)
async def composite(req: CompositeRequest) -> CompositeResponse:
    """L-CLOSE: build a market-neutral composite and show that it inherits F."""
    if not req.legs:
        raise HTTPException(status_code=400, detail="at least one leg is required")
    if set(req.legs) != set(req.weights):
        raise HTTPException(status_code=400,
                            detail="legs and weights must describe the same symbols")

    opens = {k: np.asarray(v, dtype=float) for k, v in req.legs.items()}
    try:
        series = make_composite(opens, req.weights)
    except ValueError as exc:
        # make_composite itself checks the zero weight sum, alignment and positive prices; its
        # messages are more precise than ours would be.
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    def rnd(v, k=2):
        return round(float(v), k) if v is not None and np.isfinite(v) else None

    comp_alpha = None
    leg_alpha: dict[str, float | None] = {}
    shuffled_alpha = None
    survives = None

    if req.diagnostics and len(series) > 2:
        comp_alpha = rnd(hill_tail_index(np.diff(series)))
        for name, leg in opens.items():
            leg_alpha[name] = rnd(hill_tail_index(np.diff(np.log(leg))))

        # Mechanism control: destroy the dependence between legs and keep the marginals. Without
        # it the statement "the tail persists because of dependence" cannot be supported.
        rng = np.random.default_rng(0)
        shuffled = {k: v[rng.permutation(len(v))] for k, v in opens.items()}
        try:
            shuffled_alpha = rnd(hill_tail_index(np.diff(make_composite(shuffled, req.weights))))
        except ValueError:
            shuffled_alpha = None

        heaviest = min((a for a in leg_alpha.values() if a is not None), default=None)
        if comp_alpha is not None and heaviest is not None:
            # A smaller alpha means a heavier tail. The 10 % tolerance covers sampling noise.
            survives = comp_alpha <= heaviest * 1.10

    return CompositeResponse(
        n=int(len(series)),
        legs=sorted(req.legs),
        composite=[float(v) for v in series],
        composite_tail_index_alpha=comp_alpha,
        leg_tail_index_alpha=leg_alpha,
        shuffled_tail_index_alpha=shuffled_alpha,
        tail_survives_aggregation=survives,
        non_predictive_note=_NON_PREDICTIVE_NOTE,
    )
