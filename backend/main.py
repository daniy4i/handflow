from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from logging_config import configure_logging

configure_logging()

from alembic import command
from alembic.config import Config
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from starlette.exceptions import HTTPException as StarletteHTTPException

from config import ConfigurationError, get_asl_grammar_engine, get_settings, validate_settings
from database import check_db_connection, init_db
from model.predictor import predictor
from rate_limit import limiter
from routers import (
    autocomplete,
    health,
    phrases,
    polish,
    recognition,
    sentence_ai,
    sessions,
    translate,
)
import models  # noqa: F401

logger = logging.getLogger("handflow")

ALEMBIC_INI_PATH = Path(__file__).resolve().parent / "alembic.ini"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()

    try:
        warnings = validate_settings(settings)
    except ConfigurationError as exc:
        logger.critical("Startup aborted due to invalid configuration: %s", exc)
        raise

    for warning in warnings:
        logger.warning(warning)

    app.state.model_loaded = predictor.is_loaded
    if not predictor.is_loaded:
        logger.error("HandFlowNet model failed to load: %s", predictor.load_error)

    app.state.asl_grammar = get_asl_grammar_engine()
    if app.state.asl_grammar.is_loaded:
        logger.info(
            "ASL grammar engine loaded: %s signs, %s words",
            f"{len(app.state.asl_grammar.vocabulary):,}",
            f"{len(app.state.asl_grammar.word_list):,}",
        )
    else:
        logger.warning("ASL grammar engine did not load a vocabulary file.")

    app.state.db_available = False
    # Alembic's env.py calls logging.config.fileConfig(alembic.ini) every
    # time it runs (see migrations/env.py) — even with
    # disable_existing_loggers=False, fileConfig unconditionally replaces
    # the root logger's handlers with alembic.ini's own [handler_console]
    # (plain stderr text, no timestamp, ignores LOG_FORMAT=json). Left
    # alone, the very first migration run would silently downgrade every
    # log line for the rest of the process's life — including in
    # production, where LOG_FORMAT=json is what makes logs queryable on
    # Railway. Snapshot and restore the root logger around the call so
    # this app's own logging_config.py setup always wins afterward,
    # regardless of what alembic's env.py does internally. Reproduced and
    # confirmed by hand against a real Postgres instance.
    root_logger = logging.getLogger()
    original_handlers = list(root_logger.handlers)
    original_level = root_logger.level
    try:
        # Alembic first: applies migrations/versions/*.py in order, tracked
        # via its own alembic_version table. command.upgrade() is a sync
        # call that internally does its own asyncio.run() (see
        # migrations/env.py) — run it off-thread so it gets a thread with
        # no event loop of its own, instead of colliding with the one this
        # lifespan is already running inside.
        alembic_cfg = Config(str(ALEMBIC_INI_PATH))
        await asyncio.to_thread(command.upgrade, alembic_cfg, "head")
        logger.info("Database migrations applied (alembic upgrade head)")
    except Exception as exc:
        # Not fatal: a fresh environment with no DATABASE_URL configured
        # yet, or a database that's temporarily unreachable, shouldn't
        # crash the whole app — see migrations/README for the one-time
        # `alembic stamp head` fix if this is a pre-existing database that
        # was built by create_all() before migrations existed.
        logger.warning("Alembic migration skipped or failed: %s", exc)
    finally:
        root_logger.handlers[:] = original_handlers
        root_logger.setLevel(original_level)

    try:
        # Convenience fallback for a fresh local/test database, not the
        # primary schema mechanism — create_all()'s checkfirst=True default
        # makes this a no-op for any table Alembic already created above.
        # See migrations/README.
        await init_db()
        app.state.db_available = await check_db_connection()
    except Exception as exc:
        logger.error("Database initialization failed: %s", exc)

    if not app.state.db_available:
        logger.warning(
            "Database unavailable at startup — session save/history endpoints "
            "will return 503 until it recovers. Translation itself is unaffected."
        )
        if settings.is_production:
            raise RuntimeError(
                "Database is required in production but is unavailable. "
                "Check DATABASE_URL, network access, and migrations."
            )

    app.state.startup_time = time.time()

    yield

    app.state.model_loaded = False


settings = get_settings()

app = FastAPI(title="HANDFLOW API", version="1.0.0", lifespan=lifespan)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    # Anything that reaches here is a bug, not an expected failure (expected
    # failures — bad input, missing auth, etc. — raise HTTPException and are
    # handled by FastAPI/Starlette's default handler with their own status
    # codes and detail messages). Log the real exception server-side; the
    # client only ever sees a generic message, never internals.
    logger.error(
        "Unhandled exception on %s %s", request.method, request.url.path, exc_info=exc
    )
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    # FastAPI's default HTTPException handling already avoids leaking
    # internals, but log server-side so 4xx/5xx patterns are visible in
    # aggregated logs (e.g. repeated 401s on /api/sessions, 503s from a
    # down database) without changing the response shape clients rely on.
    if exc.status_code >= 500:
        logger.error("%s %s -> %s: %s", request.method, request.url.path, exc.status_code, exc.detail)
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


app.include_router(health.router)
app.include_router(translate.router)
app.include_router(polish.router, prefix="/api")
app.include_router(sessions.router, prefix="/api")
app.include_router(autocomplete.router, prefix="/api")
app.include_router(sentence_ai.router, prefix="/api")
app.include_router(phrases.router, prefix="/api")
app.include_router(recognition.router, prefix="/api")
