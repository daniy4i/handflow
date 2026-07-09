import time
from typing import Any

import numpy as np
from fastapi import APIRouter, Request

from config import get_asl_grammar_engine, get_settings
from database import check_db_connection, ping_db
from model.predictor import predictor

router = APIRouter(tags=["health"])


@router.get("/")
async def root() -> dict[str, str]:
    return {"message": "HANDFLOW API — Real-time ASL Translation"}


@router.get("/health")
async def health_check(request: Request) -> dict[str, Any]:
    """
    Used as Railway's healthcheck target (see railway.json) and for manual
    post-deploy verification (see DEPLOYMENT.md). Reports component status
    without leaking configuration details — booleans and a version string
    only, safe to expose publicly.

    database_available does a real "SELECT 1" round trip on every call,
    deliberately -- unlike routers/sessions.py's require_db dependency
    (which reuses the cached app.state.db_available snapshot from startup
    to avoid a DB round trip on every hot-path session request), this
    endpoint's whole purpose is to be an honest, live answer: if Postgres
    goes down mid-runtime after a successful startup, this must reflect
    that immediately rather than keep reporting the stale "ok" from boot.
    """
    grammar = getattr(request.app.state, "asl_grammar", None) or get_asl_grammar_engine()
    startup_time = getattr(request.app.state, "startup_time", None)
    return {
        "status": "ok",
        "version": request.app.version,
        "model_loaded": predictor.is_loaded,
        "dictionary_loaded": bool(getattr(grammar, "is_loaded", False)),
        "database_available": await check_db_connection(),
        "uptime_seconds": int(time.time() - startup_time) if startup_time else 0,
    }


@router.get("/api/health/detailed")
async def detailed_health_check(request: Request) -> dict[str, Any]:
    startup_time = getattr(request.app.state, "startup_time", None)
    grammar = getattr(request.app.state, "asl_grammar", None) or get_asl_grammar_engine()
    settings = get_settings()

    model_check: dict[str, Any] = {
        "loaded": predictor.is_loaded,
        "classes": 0,
        "inference_test_ms": None,
    }
    if predictor.is_loaded and predictor.inference is not None:
        model_check["classes"] = int(len(predictor.inference.label_encoder.classes_))
        start = time.perf_counter()
        try:
            predictor.inference.predict(np.zeros((21, 3), dtype=np.float32), top_k=1)
            model_check["inference_test_ms"] = round((time.perf_counter() - start) * 1000, 2)
        except Exception as exc:
            model_check["error"] = str(exc)

    db_connected, db_ping_ms = await ping_db()
    checks = {
        "model": model_check,
        "dictionary": {
            "loaded": bool(getattr(grammar, "is_loaded", False)),
            "signs": len(getattr(grammar, "vocabulary", {})),
            "words": len(getattr(grammar, "word_list", [])),
        },
        "database": {"connected": db_connected, "ping_ms": db_ping_ms},
        "groq": {"key_configured": bool(settings.groq_api_key), "key_valid": None},
        "version": request.app.version,
        "uptime_seconds": int(time.time() - startup_time) if startup_time else 0,
    }

    if not model_check["loaded"]:
        status = "down"
    elif not checks["dictionary"]["loaded"] or not db_connected:
        status = "degraded"
    else:
        status = "ok"

    return {"status": status, "checks": checks}
