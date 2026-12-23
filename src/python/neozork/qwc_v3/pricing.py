# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""L-PRICE (contract §4, the pricing law) — the 10th law of F.

Fair value of ANY European payoff is a *linear functional of the one measured F*:

    V(phi, T, r) = E_{F_T^{(r)}}[ phi( S0 * exp(kappa * u) ) ]
                 = (1/N) * sum_i phi( S0 * exp(kappa * u_i) )

where u_i are the measured UNPROJECTED displacement samples of the wave over horizon T in
regime r (in ATR units), and kappa = ATR/price is the measured return scale. There is NO
Black-Scholes, NO Gaussian, NO fitting: the empirical distribution IS the pricing measure.

Optional martingale re-centering enforces the risk-neutral constraint E[S_T]=S0 (forward),
so put-call parity holds exactly. Everything here is a pure functional of the snapshot.
"""
from __future__ import annotations

import math

import numpy as np

from dataclasses import dataclass

from .calibration import CalibrationSnapshot


def return_measure(snapshot: CalibrationSnapshot, horizon: int, regime: int, kappa: float,
                   *, martingale: bool = True) -> np.ndarray:
    """The measured T-horizon log-return samples r = kappa * u (the pricing measure of F).

    With ``martingale=True`` the sample is shifted so that E[exp(r)] = 1 exactly — the
    risk-neutral / forward-neutral constraint that a martingale price measure must satisfy.
    """
    u = np.asarray(snapshot.unprojected(horizon, regime), dtype=float)
    r = kappa * u
    if martingale:
        m = float(np.mean(np.exp(r)))
        if m > 0:
            r = r - math.log(m)          # E[exp(r)] = 1  ->  E[S_T] = S0
    return r


def price_european(snapshot: CalibrationSnapshot, payoff, *, horizon: int, regime: int,
                   kappa: float, spot: float, martingale: bool = True) -> float:
    """V = mean over the measured F of payoff(S0 * exp(r)). `payoff` maps price-array->value-array."""
    r = return_measure(snapshot, horizon, regime, kappa, martingale=martingale)
    st = spot * np.exp(r)
    return float(np.mean(payoff(st)))


def call(snapshot, *, horizon, regime, kappa, spot, strike, martingale=True) -> float:
    return price_european(snapshot, lambda s: np.maximum(s - strike, 0.0),
                          horizon=horizon, regime=regime, kappa=kappa, spot=spot, martingale=martingale)


def put(snapshot, *, horizon, regime, kappa, spot, strike, martingale=True) -> float:
    return price_european(snapshot, lambda s: np.maximum(strike - s, 0.0),
                          horizon=horizon, regime=regime, kappa=kappa, spot=spot, martingale=martingale)


def straddle(snapshot, *, horizon, regime, kappa, spot, strike=None, martingale=True) -> float:
    k = spot if strike is None else strike
    return (call(snapshot, horizon=horizon, regime=regime, kappa=kappa, spot=spot, strike=k, martingale=martingale)
            + put(snapshot, horizon=horizon, regime=regime, kappa=kappa, spot=spot, strike=k, martingale=martingale))


def digital_call(snapshot, *, horizon, regime, kappa, spot, strike, martingale=True) -> float:
    """Risk-neutral P(S_T > strike) — the digital / one-touch-style price = a functional of F."""
    r = return_measure(snapshot, horizon, regime, kappa, martingale=martingale)
    return float(np.mean(spot * np.exp(r) > strike))


def variance_strike(snapshot, *, horizon: int, regime: int, kappa: float,
                    bars_per_year: float | None = None) -> float:
    """Fair variance-swap strike from F: Var of the T-horizon return, per-bar, optionally
    annualized to a vol (%) if bars_per_year is given."""
    r = return_measure(snapshot, horizon, regime, kappa, martingale=True)
    var_T = float(np.var(r, ddof=1))
    per_bar = var_T / horizon
    if bars_per_year is None:
        return per_bar
    return math.sqrt(per_bar * bars_per_year) * 100.0   # annualized vol %


# ---- Black-Scholes reference (for the "non-parametric advantage" comparison only) ----
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def bs_call(spot: float, strike: float, sigma_ann: float, t_years: float) -> float:
    if sigma_ann <= 0 or t_years <= 0:
        return max(spot - strike, 0.0)
    v = sigma_ann * math.sqrt(t_years)
    d1 = (math.log(spot / strike) + 0.5 * v * v) / v
    d2 = d1 - v
    return spot * _norm_cdf(d1) - strike * _norm_cdf(d2)


def bs_digital_call(spot: float, strike: float, sigma_ann: float, t_years: float) -> float:
    if sigma_ann <= 0 or t_years <= 0:
        return float(spot > strike)
    v = sigma_ann * math.sqrt(t_years)
    d2 = (math.log(spot / strike) - 0.5 * v * v) / v
    return _norm_cdf(d2)


def tail_dark_fraction(returns: np.ndarray, q: float = 0.01) -> dict:
    """The 'dark matter' of F — the share of tail risk INVISIBLE to the Gaussian standard model.

    Like a galaxy rotation curve, the Gaussian (visible model) under-predicts the observed
    extreme dynamics; the shortfall is the 'dark' component that L-PRICE recovers. Returns the
    empirical vs Gaussian 1%-Expected-Shortfall, the dark fraction, and the >3σ frequency ratio.
    """
    r = np.asarray(returns, float); r = r[np.isfinite(r)]
    mu, s = float(np.mean(r)), float(np.std(r, ddof=1))
    thr = float(np.quantile(r, q))
    es_emp = -float(np.mean(r[r <= thr])) if np.any(r <= thr) else float("nan")
    zc = _inv_norm_cdf(q); phi = math.exp(-zc * zc / 2) / math.sqrt(2 * math.pi)
    es_g = -(mu - s * phi / q)
    z = (r - mu) / s if s > 0 else r * 0
    freq_emp = float(np.mean(np.abs(z) > 3)); freq_g = 2 * (1 - _norm_cdf(3.0))
    return {"es_empirical": es_emp, "es_gaussian": es_g,
            "dark_fraction": (es_emp - es_g) / es_emp if es_emp else float("nan"),
            "extreme_ratio": freq_emp / freq_g if freq_g > 0 else float("nan")}


def _inv_norm_cdf(p: float) -> float:
    """Acklam's rational approximation of the inverse standard-normal CDF (no scipy dependency)."""
    a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    pl, ph = 0.02425, 1 - 0.02425
    if p < pl:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p <= ph:
        q = p - 0.5; r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
               (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)
    q = math.sqrt(-2 * math.log(1 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
           ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)


# ---- L-ARB: absence of arbitrage in prices under the measured F -------------
@dataclass(frozen=True)
class ArbitrageChecks:
    """Three mandatory properties of an arbitrage-free set of prices.

    Evidence `L-ARB.json` (n = 200000): put-call parity is exact, prices are convex and monotone.
    The Brownian control gives the same zeros, as it should: absence of arbitrage is not an
    advantage but a **correctness condition**. Any valid engine must pass it; a failure would mean
    that a risk-free profit can be built on our own model.
    """

    put_call_parity_error: float
    #: Minimum butterfly price. A negative value means convexity arbitrage.
    min_butterfly: float
    #: Monotonicity of the call in strike: the price must not rise with the strike.
    monotone_in_strike: bool
    arbitrage_free: bool


def arbitrage_checks(snapshot, *, horizon: int, regime: int, kappa: float,
                     spot: float, strikes: np.ndarray | None = None,
                     tol: float = 1e-9) -> ArbitrageChecks:
    """L-ARB: checks parity, convexity and monotonicity on a strike grid.

    Parity: C - P = S0 - K (the forward equals the spot under the martingale measure).
    Convexity: C(K-h) - 2*C(K) + C(K+h) >= 0, otherwise a butterfly has a negative price.
    Monotonicity: C(K) does not increase in K.
    """
    ks = (np.linspace(0.7, 1.3, 13) * spot) if strikes is None else np.asarray(strikes, float)
    ks = np.sort(ks[ks > 0])

    calls = np.array([call(snapshot, horizon=horizon, regime=regime, kappa=kappa,
                           spot=spot, strike=float(k)) for k in ks])
    puts = np.array([put(snapshot, horizon=horizon, regime=regime, kappa=kappa,
                         spot=spot, strike=float(k)) for k in ks])

    # Under the martingale measure E[S_T] = S0, so the forward equals the spot.
    parity_err = float(np.max(np.abs((calls - puts) - (spot - ks))))

    butterflies = calls[:-2] - 2.0 * calls[1:-1] + calls[2:]
    min_bfly = float(butterflies.min()) if len(butterflies) else 0.0

    monotone = bool(np.all(np.diff(calls) <= tol))

    return ArbitrageChecks(
        put_call_parity_error=parity_err,
        min_butterfly=min_bfly,
        monotone_in_strike=monotone,
        arbitrage_free=bool(parity_err <= 1e-6 and min_bfly >= -tol and monotone),
    )


# ---- L-GREEK: sensitivities under the measured F -----------------------------
@dataclass(frozen=True)
class Greeks:
    """Call Greeks under the measured F plus the Black-Scholes reference.

    **Agreement with Black-Scholes in the Gaussian limit is a correctness check, not an
    advantage.** The model must reproduce the known limiting case, and this must not be listed as
    an achievement.

    The substantive part is `smile_ratio`: the measured F produces a volatility smile (ATM x0.82
    in the evidence record), which Black-Scholes does not have by construction.
    """

    delta: float
    gamma: float
    vega: float
    theta: float
    bs_delta: float
    #: |delta - bs_delta|. A distance from the Gaussian reference, not a "win".
    delta_gap_vs_bs: float


def greeks(snapshot, *, horizon: int, regime: int, kappa: float, spot: float,
           strike: float, sigma_ann: float, bars_per_year: float,
           bump: float = 1e-3) -> Greeks:
    """Greeks by finite differences of the price under the measured F.

    Finite differences, not pathwise: the sample of F is fixed inside the snapshot, and repricing
    at a shifted spot uses the same realisations, so the difference estimate has no resampling
    noise.
    """
    def c(s: float, k: float = strike, mult: float = 1.0) -> float:
        return call(snapshot, horizon=horizon, regime=regime,
                    kappa=kappa * mult, spot=s, strike=k)

    h = spot * bump
    base = c(spot)
    up, down = c(spot + h), c(spot - h)

    delta = (up - down) / (2.0 * h)
    gamma = (up - 2.0 * base + down) / (h * h)

    # Vega: shift the measure scale kappa by 1 % and normalise by the change in annual
    # volatility, so that the number reads as an ordinary vega.
    dk = 0.01
    vol_base = variance_strike(snapshot, horizon=horizon, regime=regime,
                               kappa=kappa, bars_per_year=bars_per_year)
    vol_up = variance_strike(snapshot, horizon=horizon, regime=regime,
                             kappa=kappa * (1.0 + dk), bars_per_year=bars_per_year)
    dvol = (vol_up - vol_base) / 100.0
    vega = (c(spot, mult=1.0 + dk) - base) / dvol if dvol != 0 else float("nan")

    # Theta: one bar closer to expiry.
    theta = (c(spot) - base) if horizon <= 1 else (
        call(snapshot, horizon=horizon - 1, regime=regime, kappa=kappa,
             spot=spot, strike=strike) - base)

    t_years = horizon / bars_per_year if bars_per_year > 0 else 0.0
    d1 = ((math.log(spot / strike) + 0.5 * sigma_ann**2 * t_years)
          / (sigma_ann * math.sqrt(t_years))) if (sigma_ann > 0 and t_years > 0) else 0.0
    bs_delta = _norm_cdf(d1)

    return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta,
                  bs_delta=bs_delta, delta_gap_vs_bs=abs(delta - bs_delta))
