# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Isolated v3 entry must expose health without Wave2 compute routes."""

from __future__ import annotations

from fastapi.testclient import TestClient

from server.app_v3 import app


def test_isolated_health_and_version() -> None:
    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["service"] == "qwc-v3-isolated"
    assert body["version"]

    version = client.get("/v1/version")
    assert version.status_code == 200
    assert version.json()["version"] == body["version"]
    assert version.json()["name"] == "QWC v3 (isolated)"


def test_isolated_app_has_no_wave2_or_docs() -> None:
    client = TestClient(app)
    assert client.post("/v1/qwc/wave/secondary", json={}).status_code == 404
    assert client.get("/docs").status_code == 404
    assert client.get("/redoc").status_code == 404
    assert client.get("/openapi.json").status_code == 404
    assert client.post("/v3/qwc/confidence", json={}).status_code != 404
