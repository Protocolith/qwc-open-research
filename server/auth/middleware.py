# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""API key authentication middleware for FastAPI."""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from server.auth.key_manager import verify_key
from server.db.base import get_session
from server.db.models import ApiKey

API_KEY_HEADER = "X-API-Key"


async def require_api_key(
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> ApiKey:
    raw_key = request.headers.get(API_KEY_HEADER)
    if not raw_key:
        raise HTTPException(401, detail="Missing API key")

    record = await verify_key(session, raw_key)
    if record is None:
        raise HTTPException(403, detail="Invalid or expired API key")

    return record
