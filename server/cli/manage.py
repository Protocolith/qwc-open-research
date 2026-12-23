# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Rostyslav Shcherbyna
"""CLI management tool for QWC API Server.

Usage:
    uv run python -m server.cli.manage check-db
    uv run python -m server.cli.manage migrate-db
    uv run python -m server.cli.manage create-key --tenant "name"
    uv run python -m server.cli.manage list-keys
    uv run python -m server.cli.manage revoke-key <uuid>
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid

from sqlalchemy import text

from server.auth.key_manager import create_key, list_keys, revoke_key
from server.config import settings
from server.db.base import Base, async_session_factory, engine


async def cmd_create_key(args: argparse.Namespace) -> None:
    async with async_session_factory() as session:
        raw_key, record = await create_key(
            session,
            tenant_name=args.tenant,
            tier=args.tier,
            notes=args.notes,
            lifetime_days=args.days,
        )
    print(f"API Key created:")
    print(f"  Key:     {raw_key}")
    print(f"  ID:      {record.id}")
    print(f"  Tier:    {record.tier}")
    print(f"  Tenant:  {record.tenant_name}")
    print(f"  Expires: {record.expires_at.isoformat()}")
    print(f"\nSave this key — it cannot be retrieved later.")


async def cmd_list_keys(args: argparse.Namespace) -> None:
    async with async_session_factory() as session:
        keys = await list_keys(session, include_expired=args.all)
    if not keys:
        print("No API keys found.")
        return
    print(f"{'ID':<38} {'Tier':<8} {'Tenant':<25} {'Active':<8} {'Expires':<28} {'Requests'}")
    print("-" * 140)
    for k in keys:
        print(
            f"{str(k.id):<38} {k.tier:<8} {k.tenant_name:<25} "
            f"{'yes' if k.is_active else 'no':<8} {k.expires_at.isoformat():<28} {k.total_requests}"
        )


async def cmd_revoke_key(args: argparse.Namespace) -> None:
    key_id = uuid.UUID(args.key_id)
    async with async_session_factory() as session:
        ok = await revoke_key(session, key_id)
    if ok:
        print(f"Key {key_id} revoked.")
    else:
        print(f"Key {key_id} not found.", file=sys.stderr)
        sys.exit(1)


async def cmd_migrate_db(_args: argparse.Namespace) -> None:
    db_url = settings.database_url.replace("+asyncpg", "").replace("+aiosqlite", "")
    print(f"Creating tables in: {db_url.split('@')[-1]}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("Database tables created / verified.")


async def cmd_check_db(_args: argparse.Namespace) -> None:
    try:
        async with async_session_factory() as session:
            result = await session.execute(text("SELECT 1"))
            result.scalar()
        print("Database connection: OK")
    except Exception as exc:
        print(f"Database connection: FAILED — {exc}", file=sys.stderr)
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(prog="qwc-manage", description="QWC API Server management CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_create = sub.add_parser("create-key", help="Create a new API key")
    p_create.add_argument("--tenant", required=True, help="Tenant / user name")
    p_create.add_argument("--tier", default="free", choices=["free", "promo", "paid", "local"])
    p_create.add_argument("--notes", default=None, help="Admin notes")
    p_create.add_argument("--days", type=int, default=None, help=f"Lifetime (max {settings.max_key_lifetime_days})")

    p_list = sub.add_parser("list-keys", help="List API keys")
    p_list.add_argument("--all", action="store_true", help="Include inactive/expired")

    p_revoke = sub.add_parser("revoke-key", help="Revoke an API key")
    p_revoke.add_argument("key_id", help="UUID of the key to revoke")

    sub.add_parser("migrate-db", help="Create/verify database tables")
    sub.add_parser("check-db", help="Check database connectivity")

    args = parser.parse_args()

    handlers = {
        "create-key": cmd_create_key,
        "list-keys": cmd_list_keys,
        "revoke-key": cmd_revoke_key,
        "migrate-db": cmd_migrate_db,
        "check-db": cmd_check_db,
    }
    asyncio.run(handlers[args.command](args))


if __name__ == "__main__":
    main()
