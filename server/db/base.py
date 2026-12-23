# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Async SQLAlchemy engine and session factory for PostgreSQL."""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from server.config import settings

# When tests run with `pytest-xdist`, each worker creates its own engine/pool.
# Cap asyncpg pool size to prevent exhausting `postgres.max_connections`.
engine = create_async_engine(
    settings.database_url,
    echo=False,
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_pool_max_overflow,
)

async_session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


async def get_session() -> AsyncSession:  # type: ignore[misc]
    async with async_session_factory() as session:
        yield session
