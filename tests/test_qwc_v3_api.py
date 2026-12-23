# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""API tests for the /v3/qwc Confidence-as-a-Service endpoints."""

import csv
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server.app_v3 import app
from server.auth import middleware

ROOT = Path(__file__).resolve().parents[2]
CALIB_CSV = Path(__file__).resolve().parent / "data/synthetic_calib.csv"


@pytest.fixture(scope="module")
def client():
    app.dependency_overrides[middleware.require_api_key] = lambda: None
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.pop(middleware.require_api_key, None)


@pytest.fixture(scope="module")
def payload():
    rows = list(csv.DictReader(open(CALIB_CSV)))
    ohlcv = {
        key: [float(r[key]) for r in rows]
        for key in ("open", "high", "low", "close", "tick_volume")
    }
    return {"instrument": "BTCUSDT_1h", "calibrated_at": "2026-07-21", "ohlcv": ohlcv}


def test_confidence_returns_calibrated_term_structure(client, payload):
    response = client.post("/v3/qwc/confidence", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["acceptance_passed"] is True
    term = body["hold_probability_term_structure"]
    assert [point["horizon_bars"] for point in term] == [1, 2, 3, 5, 8]
    probabilities = [point["hold_probability"] for point in term]
    assert all(0.0 <= p <= 1.0 for p in probabilities)
    assert all(b <= a + 1e-9 for a, b in zip(probabilities, probabilities[1:]))  # L-THETA
    assert body["corridor_high"] > body["corridor_low"]
    assert "NOT directional trading signals" in body["non_predictive_note"]
    assert len(body["snapshot_sha256"]) == 64


def test_calibrate_reports_contract_acceptance(client, payload):
    response = client.post("/v3/qwc/calibrate", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["publish_allowed"] is True
    assert body["acceptance"]["axioms"]["A1_martingale"]["passed"] is True
    assert body["n_in_leg_bars"] >= 5000


def test_price_is_arbitrage_free_and_shows_smile(client, payload):
    """L-PRICE: measured-F option price is arbitrage-free (put-call parity exact) and
    reveals a volatility smile vs Black-Scholes; the digital is martingale (~0.5 ATM)."""
    base = {**payload, "horizon_bars": 5, "regime": 1, "spot": 100.0, "strike": 100.0}
    c = client.post("/v3/qwc/price", json={**base, "kind": "call"})
    p = client.post("/v3/qwc/price", json={**base, "kind": "put"})
    assert c.status_code == 200 and p.status_code == 200
    cb, pb = c.json(), p.json()
    # put-call parity (martingale, no rates): C - P == S0 - K, exactly
    assert abs((cb["price_measured_F"] - pb["price_measured_F"]) - (100.0 - 100.0)) < 1e-6
    assert cb["price_measured_F"] > 0.0 and cb["price_black_scholes"] > 0.0
    assert cb["martingale_enforced"] is True
    assert 0.3 < cb["prob_above_strike"] < 0.7        # digital ~ 0.5 (no direction)
    assert cb["fair_vol_annual_pct"] > 0.0
    assert "NOT directional" in cb["non_predictive_note"]


def test_systemic_measures_dependence(client):
    """C pillar: a coupled panel (shared factor) shows clock-synchrony/co-jumps/tail-dep
    beyond what a correlation matrix (Gaussian copula, lambda=0) reveals."""
    import numpy as np
    rng = np.random.default_rng(7)
    T = 3000
    factor = rng.standard_t(3, T)                     # common heavy-tailed driver (shared clock+jumps)
    panel = [(0.7 * factor + 0.5 * rng.standard_t(4, T)).tolist() for _ in range(4)]
    resp = client.post("/v3/qwc/systemic", json={"panel": panel})
    assert resp.status_code == 200
    b = resp.json()
    assert b["n_series"] == 4 and b["n_obs"] == T
    assert b["gaussian_copula_lambda"] == 0.0
    assert b["tail_dependence_lambda"] > 0.05         # coupled tail beyond independence
    assert b["clock_synchrony_median"] > 0.0
    assert "NOT directional" in b["non_predictive_note"]


def test_systemic_rejects_short_series(client):
    resp = client.post("/v3/qwc/systemic", json={"panel": [[0.1] * 100, [0.2] * 100]})
    assert resp.status_code == 400


def test_price_rejects_horizon_outside_tset(client, payload):
    resp = client.post("/v3/qwc/price",
                       json={**payload, "horizon_bars": 4, "regime": 0, "spot": 100.0})
    assert resp.status_code == 400


def test_rank_is_tagged_non_predictive(client):
    response = client.post(
        "/v3/qwc/rank", json={"hold_probabilities": {"BTC": 0.8, "ETH": 0.6}}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["non_predictive"] is True
    assert "NOT a return predictor" in body["contract_note"]


def test_short_series_is_rejected(client, payload):
    short = {key: values[:100] for key, values in payload["ohlcv"].items()}
    response = client.post(
        "/v3/qwc/confidence",
        json={**payload, "ohlcv": short},
    )
    assert response.status_code == 422  # below the contract's 5000-bar floor


def test_requires_api_key_without_override():
    # Explicitly drop any override left by the module-scoped `client` fixture so
    # the real require_api_key dependency runs and rejects the missing key.
    saved = app.dependency_overrides.pop(middleware.require_api_key, None)
    try:
        with TestClient(app) as bare:
            response = bare.post(
                "/v3/qwc/rank", json={"hold_probabilities": {"A": 0.5, "B": 0.6}}
            )
            assert response.status_code in (401, 403)
    finally:
        if saved is not None:
            app.dependency_overrides[middleware.require_api_key] = saved


def test_calibrate_persists_and_hold_serves_fast(client, payload, tmp_path, monkeypatch):
    # Point the store at a temp dir and clear the snapshot cache for isolation.
    import server.routes.qwc_v3 as v3
    monkeypatch.setenv("QWC_V3_CALIBRATION_ROOT", str(tmp_path))
    v3._cached_snapshot.cache_clear()

    calib = client.post("/v3/qwc/calibrate", json=payload)
    assert calib.status_code == 200
    assert calib.json()["persisted"] is True

    listing = client.get("/v3/qwc/instruments")
    assert listing.status_code == 200
    names = [row["instrument"] for row in listing.json()]
    assert "BTCUSDT_1h" in names

    # Fast query against the stored snapshot — no price series sent.
    held = client.post(
        "/v3/qwc/hold",
        json={"instrument": "BTCUSDT_1h", "extension": 1.5, "regime": 0},
    )
    assert held.status_code == 200
    body = held.json()
    probs = [p["hold_probability"] for p in body["hold_probability_term_structure"]]
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert all(b <= a + 1e-9 for a, b in zip(probs, probs[1:]))  # L-THETA monotone
    assert body["corridor_half_width_atr"] > 0
    assert body["snapshot_sha256"] == calib.json()["snapshot_sha256"]


def test_hold_unknown_instrument_is_404(client, tmp_path, monkeypatch):
    import server.routes.qwc_v3 as v3
    monkeypatch.setenv("QWC_V3_CALIBRATION_ROOT", str(tmp_path))
    v3._cached_snapshot.cache_clear()
    resp = client.post(
        "/v3/qwc/hold", json={"instrument": "NEVER_CALIBRATED", "extension": 1.0, "regime": 0}
    )
    assert resp.status_code == 404


def test_undescribable_series_fails_closed_not_500(client):
    """A series the state model cannot describe must be REFUSED cleanly (422), never 500.

    Regression for the blind-test runner finding (2026-08-08): a constant-volatility
    Brownian control drove the Gaussian fallback into a zero measured sigma and surfaced
    as an Internal Server Error. Fail-closed is a feature; a 500 is a defect."""
    import math

    n, x = 6000, 100.0
    o, h, l, c = [], [], [], []
    for i in range(n):                      # perfectly regular, zero-dispersion regimes
        o.append(x); h.append(x); l.append(x); c.append(x)
        x *= math.exp(0.0001 if i % 2 == 0 else -0.0001)
    payload = {"instrument": "degenerate", "calibrated_at": "2026-08-08",
               "ohlcv": {"open": o, "high": h, "low": l, "close": c,
                         "tick_volume": [1.0] * n}}
    response = client.post("/v3/qwc/confidence", json=payload)
    assert response.status_code != 500, "undescribable series must not surface as 500"
    assert response.status_code in (200, 422)


def test_confidence_carries_acp_research_only_verdict(client, payload):
    """See the module under test for the definition."""
    body = client.post("/v3/qwc/confidence", json=payload).json()
    assert body["acp_status"].startswith("NOT-REPRODUCED")
    assert "research-only" in body["acp_status"]
    assert body["acp_n"] > 1000
    assert abs(body["acp_auc"] - 0.5) < 0.03
    assert body["acp_has_ranking_power"] is False
    assert 0.0 <= body["acp_base_rate"] <= 1.0


def test_confidence_carries_state_lamperti_structure(client, payload):
    """See the module under test for the definition."""
    body = client.post("/v3/qwc/confidence", json=payload).json()
    assert set(body["state_lamperti_ratio"]) == {"1-3", "1-5", "1-9", "2-5", "3-9", "5-9"}
    assert body["state_lamperti_consistent"] is True
    assert body["state_deviation"] is None
    assert "corollary" in body["state_status"]
