# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Isolated FastAPI entry for QWC v3 R&D.

Serves the measured-distribution layer only.
Deployed on :8011 with its own QWC_V3_CALIBRATION_ROOT.
"""

from __future__ import annotations

from fastapi import FastAPI

from server.config import settings
from server.routes.qwc_v3 import router as v3_router


def create_v3_app() -> FastAPI:
    app = FastAPI(
        title="QWC v3 (isolated)",
        version=settings.core_version,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "qwc-v3-isolated",
            "version": settings.core_version,
        }

    @app.get("/v1/version")
    async def version() -> dict[str, str]:
        return {
            "name": "QWC v3 (isolated)",
            "version": settings.core_version,
            "api_version": "v3",
        }

    app.include_router(v3_router)
    return app


app = create_v3_app()
