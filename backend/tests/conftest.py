from __future__ import annotations

from collections.abc import AsyncIterator, Iterator

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from database import Base, get_db
from main import app
from rate_limit import limiter


@pytest.fixture(autouse=True)
def _reset_rate_limiter() -> Iterator[None]:
    # slowapi's default in-memory storage persists for the life of the
    # process; without resetting it, a test that intentionally exhausts a
    # rate limit (test_rate_limiting.py) would leave that endpoint
    # rate-limited for every other test that happens to run afterward in
    # the same pytest session.
    limiter.reset()
    yield
    limiter.reset()


@pytest_asyncio.fixture
async def client_db() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """
    A real (SQLite, in-memory) async database wired into the shared FastAPI
    `app` via dependency override, for endpoint tests that need genuine
    ownership-enforcement behavior (not just mocked auth) — see
    test_sessions_auth.py. Cleans up the override after each test so it
    doesn't leak into other test modules sharing the same `app` singleton.
    """
    # StaticPool: SQLite's :memory: database is per-connection by default,
    # so without a single shared connection, different requests within the
    # same test would each see an empty, table-less database.
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)

    session_factory = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)

    async def override_get_db() -> AsyncIterator[AsyncSession]:
        async with session_factory() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db

    # main.py's lifespan (which sets this from a real DB connectivity
    # check) doesn't run for a plain TestClient(app) used outside a `with`
    # block, so routers/sessions.py's require_db dependency would 503
    # every request by default. This fixture's DB genuinely is available.
    previous_db_available = getattr(app.state, "db_available", False)
    app.state.db_available = True

    try:
        yield session_factory
    finally:
        app.dependency_overrides.pop(get_db, None)
        app.state.db_available = previous_db_available
        await engine.dispose()
