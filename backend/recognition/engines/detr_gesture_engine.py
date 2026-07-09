"""Production-safe optional DETR gesture engine.

Sits between the raw model runtime (recognition/detr_runtime.py) and any
future caller (a route, the WS pipeline). Owns policy:

  - DOUBLE feature gate, both default OFF: ENABLE_DETR_GESTURE_ENGINE
    (the engine exists) and ENABLE_FRAME_INFERENCE (the backend may
    accept raw frames at all -- the privacy-critical switch). Either off
    -> every call raises DetrUnavailableError whose message starts with
    "DETR unavailable" for the frontend to display verbatim.
  - process-wide sliding-window rate limit (a route should ADD per-client
    slowapi limits on top; this floor holds even if a future route
    forgets).
  - frame validation incl. a max image size, BEFORE the model loads --
    disabled or rate-limited calls never even inspect the frame.
  - configurable confidence threshold (env override, else the evaluation
    report recommendation, else the exported bundle's default) applied
    HERE over the runtime's raw detections.
  - normalized result shape (RecognitionResult below).

Scope guarantees: this engine emits whole-word gesture candidates only.
It is not imported by the WS landmark pipeline, never touches Spelling
Mode, and never feeds sentenceBuilder directly -- fusing its output into
the product flow is a separate, explicitly-gated integration task.

No webcam access, no OpenCV, no loops, nothing runs at import time.
Frames are never logged and never persisted.
"""
from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

import numpy as np

from config import Settings, get_settings
from recognition.detr_runtime import (
    DetrRuntime,
    DetrRuntimeError,
    FrameValidationError,
    validate_frame,
)

# Exact wire shape (requirement 19). bbox is [cx, cy, w, h] normalized to
# [0, 1] relative to the ORIGINAL frame -- resolution-independent, callers
# scale to pixels themselves.
RecognitionResult = Dict[str, Any]  # {label, type, confidence, bbox, engine, inference_ms}

UNAVAILABLE_PREFIX = "DETR unavailable"
PUBLIC_EVALUATION_KEYS = (
    "model_version",
    "trained_classes",
    "shippable_classes",
    "recommended_threshold",
    "evaluation_date",
    "negative_false_positive_rate",
    "limitations",
)


class DetrUnavailableError(RuntimeError):
    """Engine disabled or model missing. str(exc) is frontend-ready and
    always starts with 'DETR unavailable'."""


class RateLimitExceededError(RuntimeError):
    """Process-wide inference budget exhausted (maps to HTTP 429)."""


@dataclass
class DetrEngineConfig:
    engine_enabled: bool
    frame_inference_enabled: bool
    model_bundle_path: Path
    evaluation_report_path: Path
    shippable_classes: Optional[List[str]] = None
    device: str = "auto"
    # None -> use the evaluation report recommendation, then bundle default.
    confidence_threshold: Optional[float] = None
    max_image_dim: int = 1920
    rate_limit_per_minute: int = 120

    @classmethod
    def from_settings(cls, settings: Settings) -> "DetrEngineConfig":
        return cls(
            engine_enabled=settings.enable_detr_gesture_engine,
            frame_inference_enabled=settings.enable_frame_inference,
            model_bundle_path=Path(settings.detr_model_bundle_path),
            evaluation_report_path=Path(settings.detr_evaluation_report_path),
            shippable_classes=settings.detr_shippable_classes_list,
            device=settings.detr_device,
            confidence_threshold=settings.detr_confidence_threshold,
            max_image_dim=settings.detr_max_image_dim,
            rate_limit_per_minute=settings.detr_rate_limit_per_minute,
        )

    @property
    def class_map_path(self) -> Path:
        return self.model_bundle_path.with_suffix(".json")


class _SlidingWindowLimiter:
    """Thread-safe process-wide N-calls-per-60s window."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._events: Deque[float] = deque()
        self._lock = threading.Lock()

    def allow(self) -> bool:
        now = time.monotonic()
        with self._lock:
            while self._events and now - self._events[0] > 60.0:
                self._events.popleft()
            if len(self._events) >= self.per_minute:
                return False
            self._events.append(now)
            return True


class DetrGestureEngine:
    def __init__(self, config: DetrEngineConfig, runtime: Optional[DetrRuntime] = None) -> None:
        """``runtime`` is injectable for tests; in production it is loaded
        lazily on the first prediction, never at construction/import."""
        self.config = config
        self._runtime = runtime
        self._runtime_error: Optional[str] = None
        self._evaluation_summary: Optional[Dict[str, Any]] = None
        self._evaluation_error: Optional[str] = None
        self._runtime_lock = threading.Lock()
        self._evaluation_lock = threading.Lock()
        self._limiter = _SlidingWindowLimiter(config.rate_limit_per_minute)

    # ── availability ─────────────────────────────────────────────────

    @staticmethod
    def _public_evaluation_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
        return {key: summary.get(key) for key in PUBLIC_EVALUATION_KEYS}

    def _load_evaluation_summary(self) -> Dict[str, Any]:
        if self._evaluation_summary is not None:
            return self._evaluation_summary
        if self._evaluation_error is not None:
            raise DetrUnavailableError(self._evaluation_error)

        with self._evaluation_lock:
            if self._evaluation_summary is not None:
                return self._evaluation_summary
            if self._evaluation_error is not None:
                raise DetrUnavailableError(self._evaluation_error)

            bundle_path = Path(self.config.model_bundle_path)
            class_map_path = self.config.class_map_path
            report_path = Path(self.config.evaluation_report_path)

            try:
                if not bundle_path.exists():
                    raise DetrUnavailableError(
                        f"{UNAVAILABLE_PREFIX}: model bundle not found at {bundle_path}"
                    )
                if not class_map_path.exists():
                    raise DetrUnavailableError(
                        f"{UNAVAILABLE_PREFIX}: class map not found at {class_map_path}"
                    )
                if not report_path.exists():
                    raise DetrUnavailableError(
                        f"{UNAVAILABLE_PREFIX}: evaluation report not found at {report_path}"
                    )

                with open(class_map_path, "r", encoding="utf-8") as fh:
                    class_map = json.load(fh)
                trained_classes = class_map.get("classes")
                if not isinstance(trained_classes, list) or not all(
                    isinstance(item, str) and item for item in trained_classes
                ):
                    raise DetrUnavailableError(
                        f"{UNAVAILABLE_PREFIX}: class map at {class_map_path} has no valid classes list"
                    )

                with open(report_path, "r", encoding="utf-8") as fh:
                    report = json.load(fh)
                safe_from_report = report.get("classes_safe_to_ship")
                if not isinstance(safe_from_report, list) or not all(
                    isinstance(item, str) and item for item in safe_from_report
                ):
                    raise DetrUnavailableError(
                        f"{UNAVAILABLE_PREFIX}: evaluation report at {report_path} "
                        "has no valid classes_safe_to_ship list"
                    )

                safe_set = set(safe_from_report)
                unknown_safe = sorted(safe_set - set(trained_classes))
                if unknown_safe:
                    raise DetrUnavailableError(
                        f"{UNAVAILABLE_PREFIX}: evaluation report marks classes not in model: "
                        f"{unknown_safe}"
                    )

                if self.config.shippable_classes is None:
                    shippable = [name for name in trained_classes if name in safe_set]
                else:
                    requested = [name for name in self.config.shippable_classes if name in safe_set]
                    shippable = [name for name in trained_classes if name in requested]
                if not shippable:
                    raise DetrUnavailableError(
                        f"{UNAVAILABLE_PREFIX}: no shippable classes remain after applying "
                        "evaluation report and DETR_SHIPPABLE_CLASSES"
                    )

                metrics = report.get("metrics_at_recommended", {})
                negatives = metrics.get("negatives", {}) if isinstance(metrics, dict) else {}
                limitations: List[str] = []
                for key in ("blockers", "known_failure_modes"):
                    value = report.get(key)
                    if isinstance(value, list):
                        limitations.extend(str(item) for item in value)
                if report.get("production_readiness") != "pass":
                    limitations.append(
                        f"production_readiness={report.get('production_readiness', 'unknown')}"
                    )

                summary = {
                    "model_version": bundle_path.stem,
                    "model_bundle_path": str(bundle_path),
                    "class_map_path": str(class_map_path),
                    "evaluation_report_path": str(report_path),
                    "trained_classes": trained_classes,
                    "shippable_classes": shippable,
                    "experimental_classes": [
                        item.get("class")
                        for item in report.get("classes_experimental", [])
                        if isinstance(item, dict) and isinstance(item.get("class"), str)
                    ],
                    "recommended_threshold": float(
                        report.get("recommended_confidence_threshold", 0.0)
                    ),
                    "evaluation_date": report.get("generated_at"),
                    "negative_false_positive_rate": negatives.get("fp_image_rate"),
                    "production_readiness": report.get("production_readiness"),
                    "limitations": sorted(dict.fromkeys(limitations)),
                }
                self._evaluation_summary = summary
                return summary
            except DetrUnavailableError as exc:
                self._evaluation_error = str(exc)
                raise
            except Exception as exc:
                self._evaluation_error = f"{UNAVAILABLE_PREFIX}: could not read evaluation metadata: {exc}"
                raise DetrUnavailableError(self._evaluation_error) from exc

    def _unavailable_reason(self) -> Optional[str]:
        if not self.config.engine_enabled:
            return f"{UNAVAILABLE_PREFIX}: ENABLE_DETR_GESTURE_ENGINE is off"
        if not self.config.frame_inference_enabled:
            return f"{UNAVAILABLE_PREFIX}: ENABLE_FRAME_INFERENCE is off"
        if self._runtime_error is not None:
            return self._runtime_error
        if self._evaluation_error is not None:
            return self._evaluation_error
        return None

    def status(self) -> Dict[str, Any]:
        """Cheap health surface for a future route: never loads the model."""
        reason = self._unavailable_reason()
        summary = None
        if reason is None:
            try:
                summary = self._public_evaluation_summary(self._load_evaluation_summary())
            except DetrUnavailableError as exc:
                reason = str(exc)
        return {
            "available": reason is None,
            "reason": reason,
            "engine": "detr",
            "evaluation": summary if reason is None else None,
        }

    def evaluation_summary(self) -> Dict[str, Any]:
        return self._public_evaluation_summary(self._load_evaluation_summary())

    def _get_runtime(self) -> DetrRuntime:
        if self._runtime is not None:
            return self._runtime
        with self._runtime_lock:
            if self._runtime is None:
                try:
                    self._runtime = DetrRuntime(self.config.model_bundle_path, self.config.device)
                except DetrRuntimeError as exc:
                    # Cache the failure so a missing artifact doesn't cost a
                    # filesystem probe per frame, but keep the message.
                    self._runtime_error = f"{UNAVAILABLE_PREFIX}: {exc}"
                    raise DetrUnavailableError(self._runtime_error) from exc
        return self._runtime

    # ── the pure prediction function ─────────────────────────────────

    def predict_frame(self, image: np.ndarray) -> List[RecognitionResult]:
        """RGB uint8 HxWx3 frame -> gesture detections above the configured
        confidence threshold. Raises instead of returning [] when the
        engine cannot run at all: an empty list always means "ran fine,
        saw nothing," never "was disabled."

        No side effects: nothing is logged about the frame, nothing is
        persisted, and no reference to the frame survives the call.
        """
        reason = self._unavailable_reason()
        if reason is not None:
            raise DetrUnavailableError(reason)
        evaluation = self._load_evaluation_summary()
        if not self._limiter.allow():
            raise RateLimitExceededError(
                f"DETR inference budget exceeded ({self.config.rate_limit_per_minute}/min)"
            )
        validate_frame(image, self.config.max_image_dim)

        runtime = self._get_runtime()
        raw, inference_ms = runtime.infer(image)

        threshold = (
            self.config.confidence_threshold
            if self.config.confidence_threshold is not None
            else evaluation["recommended_threshold"] or runtime.default_threshold
        )
        shippable = set(evaluation["shippable_classes"])
        inference_ms = round(inference_ms, 2)
        return [
            {
                "label": runtime.classes[det["label_id"]],
                "type": "gesture",
                "confidence": round(det["score"], 4),
                "bbox": det["box_cxcywh"],
                "engine": "detr",
                "inference_ms": inference_ms,
            }
            for det in raw
            if det["score"] >= threshold and runtime.classes[det["label_id"]] in shippable
        ]


# ── module-level convenience (lazy singleton; nothing loads on import) ──

_default_engine: Optional[DetrGestureEngine] = None
_default_engine_lock = threading.Lock()


def get_engine() -> DetrGestureEngine:
    global _default_engine
    if _default_engine is None:
        with _default_engine_lock:
            if _default_engine is None:
                _default_engine = DetrGestureEngine(
                    DetrEngineConfig.from_settings(get_settings())
                )
    return _default_engine


def reset_engine() -> None:
    """Test/ops hook: drop the singleton so changed settings take effect."""
    global _default_engine
    with _default_engine_lock:
        _default_engine = None


def predict_frame(image: np.ndarray) -> List[RecognitionResult]:
    """Requirement 3's entry point. See DetrGestureEngine.predict_frame."""
    return get_engine().predict_frame(image)
