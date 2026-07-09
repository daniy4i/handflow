from __future__ import annotations

import time

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import DeclarativeBase

from config import get_settings


settings = get_settings()

engine = create_async_engine(
    settings.database_url,
    pool_pre_ping=True,
)
AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


class Base(DeclarativeBase):
    pass


async def init_db() -> None:
    # Only creates tables that don't already exist (checkfirst=True is
    # create_all's default) — a zero-setup convenience for a fresh local
    # database and for the in-memory SQLite tests use (which never run
    # migrations), and a harmless no-op in any environment where
    # main.py's lifespan already ran `alembic upgrade head` first. It does
    # not apply incremental schema changes to an existing table; that's
    # what Alembic (migrations/) is for. See migrations/README.
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)


async def check_db_connection() -> bool:
    """
    A real round-trip, not just "did init_db() not throw" — used at startup
    to decide whether session endpoints should be enabled (see main.py's
    lifespan and routers/sessions.py's require_db dependency).
    """
    try:
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
        return True
    except Exception:
        return False


async def ping_db() -> tuple[bool, float | None]:
    start = time.perf_counter()
    try:
        async with engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
        return True, round((time.perf_counter() - start) * 1000, 2)
    except Exception:
        return False, None


async def get_db() -> AsyncSession:
    async with AsyncSessionLocal() as session:
        yield session
