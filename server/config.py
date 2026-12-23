# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""Server configuration from environment variables (prefix ``QWC_``).

There is no default secret on purpose: the server does not start until ``QWC_SECRET_KEY`` is set.
Generate one with ``python -c "import secrets; print(secrets.token_hex(32))"``.
"""

from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings

from server.version_info import API_SERVER_SEMVER


class Settings(BaseSettings):
    server_host: str = "127.0.0.1"
    server_port: int = 8000

    #: PostgreSQL holds the hashed API keys. Pass credentials only through the environment.
    database_url: str = "postgresql+asyncpg://localhost:5432/qwc"
    db_pool_size: int = 5
    db_pool_max_overflow: int = 10

    secret_key: str = Field(min_length=32)
    api_key_prefix: str = "qwc_"
    max_key_lifetime_days: int = 30

    core_version: str = API_SERVER_SEMVER

    model_config = {"env_prefix": "QWC_", "env_file": ".env", "extra": "ignore"}

    @field_validator("database_url")
    @classmethod
    def _normalize_database_url(cls, v: str) -> str:
        # Operators often provide a plain Postgres URL; the async engine needs +asyncpg.
        if v.startswith("postgresql://"):
            return "postgresql+asyncpg://" + v.removeprefix("postgresql://")
        return v


settings = Settings()
