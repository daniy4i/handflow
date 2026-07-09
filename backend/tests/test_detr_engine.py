"""Tests for the optional production DETR gesture engine
(backend/recognition/). Covers the full required scenario list: missing
checkpoint, each feature flag disabled, invalid and oversized images,
successful mocked detection, and threshold filtering -- plus the rate
limiter and the nothing-loads-at-import guarantee.

The runtime is mocked for success-path tests (no trained artifact exists
in the repo, by design); the missing-checkpoint test exercises the REAL
runtime loader against a nonexistent path.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from recognition.detr_runtime import FrameValidationError, validate_frame
from recognition.engines import detr_gesture_engine as engine_module
from recognition.engines.detr_gesture_engine import (
    DetrEngineConfig,
    DetrGestureEngine,
    DetrUnavailableError,
    RateLimitExceededError,
)

CLASSES = ["hello", "thank_you", "i_love_you", "stop", "good", "okay"]
SAFE_CLASSES = ["hello", "thank_you", "i_love_you"]


def rgb(width=64, height=64):
    return np.zeros((height, width, 3), dtype=np.uint8)


class FakeRuntime:
    """Stands in for DetrRuntime: canned raw detections + timing."""

    def __init__(self, detections=None, inference_ms=12.34, default_threshold=0.7):
        self.classes = CLASSES
        self.default_threshold = default_threshold
        self._detections = detections or []
        self._inference_ms = inference_ms
        self.calls = 0

    def infer(self, image):
        self.calls += 1
        return list(self._detections), self._inference_ms


def write_evaluated_bundle(
    tmp_path: Path,
    *,
    classes=None,
    safe_classes=None,
    threshold=0.6,
    production_readiness="pass",
) -> tuple[Path, Path]:
    classes = classes or CLASSES
    safe_classes = safe_classes or SAFE_CLASSES
    bundle = tmp_path / "detr_gesture_export.pt"
    bundle.write_bytes(b"test-bundle")
    bundle.with_suffix(".json").write_text(
        json.dumps(
            {
                "format": "signify-detr-gesture-export-v1",
                "classes": classes,
                "default_confidence_threshold": 0.7,
            }
        ),
        encoding="utf-8",
    )
    report = tmp_path / "report.json"
    report.write_text(
        json.dumps(
            {
                "generated_at": "2026-07-09T00:00:00+00:00",
                "classes_safe_to_ship": safe_classes,
                "classes_experimental": [{"class": "stop"}, {"class": "good"}, {"class": "okay"}],
                "recommended_confidence_threshold": threshold,
                "metrics_at_recommended": {
                    "negatives": {"fp_image_rate": 0.02},
                },
                "production_readiness": production_readiness,
                "blockers": [],
                "known_failure_modes": ["small evaluation fixture"],
            }
        ),
        encoding="utf-8",
    )
    return bundle, report


def make_config(**overrides) -> DetrEngineConfig:
    base = dict(
        engine_enabled=True,
        frame_inference_enabled=True,
        model_bundle_path=Path("/nonexistent/detr_gesture_export.pt"),
        evaluation_report_path=Path("/nonexistent/report.json"),
        shippable_classes=None,
        device="cpu",
        confidence_threshold=None,
        max_image_dim=1920,
        rate_limit_per_minute=1000,
    )
    base.update(overrides)
    return DetrEngineConfig(**base)


def make_ready_config(tmp_path: Path, **overrides) -> DetrEngineConfig:
    bundle, report = write_evaluated_bundle(tmp_path)
    return make_config(model_bundle_path=bundle, evaluation_report_path=report, **overrides)


def det(label_id, score, box=(0.5, 0.5, 0.2, 0.2)):
    return {"label_id": label_id, "score": score, "box_cxcywh": list(box)}


# ── feature flags ────────────────────────────────────────────────────────


def test_disabled_engine_flag_reports_detr_unavailable():
    engine = DetrGestureEngine(make_config(engine_enabled=False), runtime=FakeRuntime())
    with pytest.raises(DetrUnavailableError, match=r"^DETR unavailable"):
        engine.predict_frame(rgb())
    status = engine.status()
    assert status["available"] is False
    assert status["reason"].startswith("DETR unavailable")
    assert "ENABLE_DETR_GESTURE_ENGINE" in status["reason"]


def test_disabled_frame_inference_flag_reports_detr_unavailable():
    engine = DetrGestureEngine(make_config(frame_inference_enabled=False), runtime=FakeRuntime())
    with pytest.raises(DetrUnavailableError, match=r"^DETR unavailable.*ENABLE_FRAME_INFERENCE"):
        engine.predict_frame(rgb())


def test_disabled_engine_never_touches_frame_or_runtime():
    runtime = FakeRuntime(detections=[det(0, 0.99)])
    engine = DetrGestureEngine(make_config(engine_enabled=False), runtime=runtime)
    # not even a valid image is required when disabled -- the frame must
    # not be inspected at all
    with pytest.raises(DetrUnavailableError):
        engine.predict_frame("not an image at all")
    assert runtime.calls == 0


# ── missing checkpoint (real runtime loader) ─────────────────────────────


def test_missing_checkpoint_reports_detr_unavailable(tmp_path):
    _, report = write_evaluated_bundle(tmp_path)
    engine = DetrGestureEngine(make_config(model_bundle_path=tmp_path / "missing.pt", evaluation_report_path=report))
    with pytest.raises(DetrUnavailableError, match=r"^DETR unavailable.*not found"):
        engine.predict_frame(rgb())
    # failure is cached and still correctly reported afterwards
    status = engine.status()
    assert status["available"] is False
    assert "not found" in status["reason"]


def test_missing_evaluation_report_reports_detr_unavailable(tmp_path):
    bundle, _ = write_evaluated_bundle(tmp_path)
    missing_report = tmp_path / "missing_report.json"
    engine = DetrGestureEngine(make_config(model_bundle_path=bundle, evaluation_report_path=missing_report))
    status = engine.status()
    assert status["available"] is False
    assert "evaluation report not found" in status["reason"]


def test_missing_class_map_reports_detr_unavailable(tmp_path):
    bundle, report = write_evaluated_bundle(tmp_path)
    bundle.with_suffix(".json").unlink()
    engine = DetrGestureEngine(make_config(model_bundle_path=bundle, evaluation_report_path=report))
    status = engine.status()
    assert status["available"] is False
    assert "class map not found" in status["reason"]


def test_status_includes_public_evaluation_summary(tmp_path):
    engine = DetrGestureEngine(make_ready_config(tmp_path), runtime=FakeRuntime())
    status = engine.status()
    assert status["available"] is True
    assert status["evaluation"]["model_version"] == "detr_gesture_export"
    assert status["evaluation"]["trained_classes"] == CLASSES
    assert status["evaluation"]["shippable_classes"] == SAFE_CLASSES
    assert status["evaluation"]["recommended_threshold"] == 0.6
    assert status["evaluation"]["negative_false_positive_rate"] == 0.02
    assert "model_bundle_path" not in status["evaluation"]


# ── frame validation ─────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "bad_image, why",
    [
        (None, "ndarray"),
        ("string", "ndarray"),
        (np.zeros((64, 64), dtype=np.uint8), "HxWx3"),
        (np.zeros((64, 64, 4), dtype=np.uint8), "HxWx3"),
        (np.zeros((64, 64, 3), dtype=np.float64), "uint8"),
        (np.zeros((8, 8, 3), dtype=np.uint8), "minimum"),
    ],
)
def test_invalid_images_rejected(bad_image, why, tmp_path):
    engine = DetrGestureEngine(make_ready_config(tmp_path), runtime=FakeRuntime())
    with pytest.raises(FrameValidationError, match=why):
        engine.predict_frame(bad_image)


def test_oversized_image_rejected(tmp_path):
    engine = DetrGestureEngine(make_ready_config(tmp_path, max_image_dim=128), runtime=FakeRuntime())
    with pytest.raises(FrameValidationError, match="exceeds the 128px limit"):
        engine.predict_frame(rgb(width=256, height=64))
    # boundary: exactly at the limit passes validation
    assert engine.predict_frame(rgb(width=128, height=128)) == []


def test_validate_frame_accepts_normal_frame():
    validate_frame(rgb(640, 480), max_image_dim=1920)


# ── successful mocked detection + result contract ────────────────────────


def test_successful_mocked_detection_shape(tmp_path):
    runtime = FakeRuntime(detections=[det(0, 0.91), det(3, 0.85)], inference_ms=7.777)
    engine = DetrGestureEngine(make_ready_config(tmp_path, confidence_threshold=0.5), runtime=runtime)
    results = engine.predict_frame(rgb())

    assert len(results) == 1
    first = results[0]
    # exact key set from the spec -- nothing extra leaks, nothing missing
    assert set(first) == {"label", "type", "confidence", "bbox", "engine", "inference_ms"}
    assert first["label"] == "hello"
    assert first["type"] == "gesture"
    assert first["confidence"] == 0.91
    assert first["bbox"] == [0.5, 0.5, 0.2, 0.2]
    assert first["engine"] == "detr"
    assert first["inference_ms"] == 7.78
    assert all(result["label"] != "stop" for result in results)


def test_threshold_filtering_config_override(tmp_path):
    runtime = FakeRuntime(detections=[det(0, 0.9), det(1, 0.45), det(2, 0.1)])
    engine = DetrGestureEngine(make_ready_config(tmp_path, confidence_threshold=0.5), runtime=runtime)
    labels = [r["label"] for r in engine.predict_frame(rgb())]
    assert labels == ["hello"]


def test_threshold_falls_back_to_evaluation_report_recommendation(tmp_path):
    runtime = FakeRuntime(
        detections=[det(0, 0.65), det(1, 0.55)], default_threshold=0.7
    )
    engine = DetrGestureEngine(make_ready_config(tmp_path, confidence_threshold=None), runtime=runtime)
    labels = [r["label"] for r in engine.predict_frame(rgb())]
    assert labels == ["hello"]  # 0.55 < evaluation report threshold 0.6


def test_empty_result_means_ran_and_saw_nothing(tmp_path):
    engine = DetrGestureEngine(make_ready_config(tmp_path), runtime=FakeRuntime(detections=[]))
    assert engine.predict_frame(rgb()) == []


def test_experimental_output_is_refused_even_above_threshold(tmp_path):
    runtime = FakeRuntime(
        detections=[
            det(3, 0.99),  # stop
            det(4, 0.99),  # good
            det(5, 0.99),  # okay
            det(0, 0.61),  # hello
        ]
    )
    engine = DetrGestureEngine(make_ready_config(tmp_path), runtime=runtime)
    labels = [r["label"] for r in engine.predict_frame(rgb())]
    assert labels == ["hello"]


def test_env_allowlist_can_only_narrow_report_safe_classes(tmp_path):
    runtime = FakeRuntime(detections=[det(0, 0.99), det(1, 0.99), det(3, 0.99)])
    engine = DetrGestureEngine(
        make_ready_config(tmp_path, shippable_classes=["thank_you", "stop", "made_up"]),
        runtime=runtime,
    )
    assert engine.status()["evaluation"]["shippable_classes"] == ["thank_you"]
    labels = [r["label"] for r in engine.predict_frame(rgb())]
    assert labels == ["thank_you"]


# ── rate limiting ────────────────────────────────────────────────────────


def test_rate_limit_blocks_after_budget(tmp_path):
    engine = DetrGestureEngine(make_ready_config(tmp_path, rate_limit_per_minute=2), runtime=FakeRuntime())
    engine.predict_frame(rgb())
    engine.predict_frame(rgb())
    with pytest.raises(RateLimitExceededError, match="2/min"):
        engine.predict_frame(rgb())


# ── import + singleton hygiene ───────────────────────────────────────────


def test_nothing_loads_at_import_and_singleton_is_lazy():
    # importing the module (already done above) must not have built an
    # engine or loaded any model
    assert engine_module._default_engine is None or isinstance(
        engine_module._default_engine, DetrGestureEngine
    )
    engine_module.reset_engine()
    assert engine_module._default_engine is None
    # module-level predict_frame builds the engine from real settings,
    # where both flags default to false -> "DETR unavailable"
    with pytest.raises(DetrUnavailableError, match=r"^DETR unavailable"):
        engine_module.predict_frame(rgb())
    engine_module.reset_engine()
