"""Recognition engine capabilities + the optional DETR frame endpoint.

GET  /api/recognition/capabilities
    Which engines exist and whether each is usable right now. Cheap,
    unauthenticated, never loads the DETR model -- the frontend calls it
    to decide whether to even offer the Enhanced Gesture Engine toggle.

POST /api/recognition/detr/frame
    Runs ONE image through the DETR gesture engine. Gated by BOTH env
    flags (ENABLE_DETR_GESTURE_ENGINE + ENABLE_FRAME_INFERENCE, default
    false) -- while either is off this returns 503 with a detail string
    starting "DETR unavailable", which the frontend shows verbatim.

Privacy contract (mirrors recognition/detr_runtime.py): the frame lives
in memory for exactly one prediction. It is never written to disk, never
logged (log lines and error details carry sizes/shapes only), and no
reference to it survives the request. The raw-bytes body (image/jpeg)
avoids multipart parsing entirely.
"""
from __future__ import annotations

import io

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from PIL import Image

from config import get_settings
from rate_limit import limiter
from recognition.detr_runtime import FrameValidationError
from recognition.engines import detr_gesture_engine
from recognition.engines.detr_gesture_engine import (
    DetrUnavailableError,
    RateLimitExceededError,
)

router = APIRouter(prefix="/recognition", tags=["recognition"])

# Per-client ceiling on top of the engine's process-wide budget.
FRAME_RATE_LIMIT = "120/minute"
MAX_FRAME_BYTES = 8_000_000  # a 1080p JPEG is well under 1 MB


@router.get("/capabilities")
def get_capabilities() -> dict:
    """The landmark and rule-gesture engines are the always-on production
    pipeline; DETR reports its live flag/artifact state."""
    return {
        "engines": {
            "landmark": {"engine": "landmark", "available": True, "reason": None},
            "rule_gesture": {"engine": "rule_gesture", "available": True, "reason": None},
            "detr": detr_gesture_engine.get_engine().status(),
        }
    }


@router.get("/detr/evaluation")
def get_detr_evaluation() -> dict:
    """Public, sanitized evaluation metadata for the optional DETR engine.

    This intentionally returns 503 unless the same production availability
    gate used by frame inference passes: both feature flags on, exported
    bundle present, class-map sidecar present, and evaluation report present.
    """
    engine = detr_gesture_engine.get_engine()
    status = engine.status()
    if not status["available"]:
        raise HTTPException(status_code=503, detail=status["reason"] or "DETR unavailable")
    return engine.evaluation_summary()


@router.post("/detr/frame")
@limiter.limit(FRAME_RATE_LIMIT)
async def detr_frame(request: Request) -> dict:
    # Availability FIRST, before the body is read or decoded: a disabled
    # deployment must never process uploaded frame bytes at all (mirrors
    # the engine's own flags-before-frame ordering).
    status = detr_gesture_engine.get_engine().status()
    if not status["available"]:
        raise HTTPException(status_code=503, detail=status["reason"] or "DETR unavailable")

    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > MAX_FRAME_BYTES:
                raise HTTPException(status_code=413, detail="frame exceeds the size limit")
        except ValueError:
            raise HTTPException(status_code=422, detail="invalid content-length header")

    body = await request.body()
    if not body:
        raise HTTPException(status_code=422, detail="empty body -- send raw image bytes")
    if len(body) > MAX_FRAME_BYTES:
        raise HTTPException(status_code=413, detail="frame exceeds the size limit")

    try:
        with Image.open(io.BytesIO(body)) as img:
            width, height = img.size
            max_dim = get_settings().detr_max_image_dim
            # Reject on declared dimensions BEFORE decoding pixel data, so a
            # decompression-bomb image never allocates its full size here.
            if width > max_dim or height > max_dim:
                raise HTTPException(
                    status_code=422,
                    detail=f"image {width}x{height} exceeds the {max_dim}px limit",
                )
            frame = np.asarray(img.convert("RGB"), dtype=np.uint8)
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=422, detail="body is not a decodable image")

    try:
        detections = detr_gesture_engine.get_engine().predict_frame(frame)
    except DetrUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except RateLimitExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc))
    except FrameValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    return {"engine": "detr", "detections": detections, "count": len(detections)}
