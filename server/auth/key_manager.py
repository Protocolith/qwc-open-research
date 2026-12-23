# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""API key lifecycle: create, verify, list, revoke."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import uuid
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from server.config import settings
from server.db.models import ApiKey


def _hash_key(raw_key: str) -> str:
    return hmac.new(
        settings.secret_key.encode(), raw_key.encode(), hashlib.sha256
    ).hexdigest()


def generate_raw_key() -> str:
    token = secrets.token_urlsafe(32)
    return f"{settings.api_key_prefix}{token}"


async def create_key(
    session: AsyncSession,
    tenant_name: str,
    tier: str = "free",
    notes: str | None = None,
    lifetime_days: int | None = None,
) -> tuple[str, ApiKey]:
    """Create a new API key. Returns (raw_key, db_record)."""
    days = min(lifetime_days or settings.max_key_lifetime_days, settings.max_key_lifetime_days)
    raw_key = generate_raw_key()
    now = datetime.now(timezone.utc)

    record = ApiKey(
        id=uuid.uuid4(),
        key_hash=_hash_key(raw_key),
        tier=tier,
        tenant_name=tenant_name,
        notes=notes,
        created_at=now,
        expires_at=now + timedelta(days=days),
    )
    session.add(record)
    await session.commit()
    await session.refresh(record)
    return raw_key, record


async def verify_key(session: AsyncSession, raw_key: str) -> ApiKey | None:
    """Verify a raw API key, return record if valid and active."""
    h = _hash_key(raw_key)
    stmt = select(ApiKey).where(ApiKey.key_hash == h)
    result = await session.execute(stmt)
    record = result.scalar_one_or_none()

    if record is None:
        return None
    if not record.is_active:
        return None
    if record.expires_at.replace(tzinfo=timezone.utc) < datetime.now(timezone.utc):
        return None

    record.total_requests += 1
    record.last_used_at = datetime.now(timezone.utc)
    await session.commit()
    return record


async def list_keys(session: AsyncSession, include_expired: bool = False) -> list[ApiKey]:
    stmt = select(ApiKey).order_by(ApiKey.created_at.desc())
    if not include_expired:
        stmt = stmt.where(ApiKey.is_active.is_(True))
    result = await session.execute(stmt)
    return list(result.scalars().all())


async def revoke_key(session: AsyncSession, key_id: uuid.UUID) -> bool:
    stmt = select(ApiKey).where(ApiKey.id == key_id)
    result = await session.execute(stmt)
    record = result.scalar_one_or_none()
    if record is None:
        return False
    record.is_active = False
    await session.commit()
    return True
