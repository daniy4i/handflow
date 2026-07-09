"""Route tests for /api/recognition/* -- the capabilities surface the
frontend polls before offering the Enhanced Gesture Engine toggle, and
the flag-gated DETR frame endpoint. Engine internals are covered by
test_detr_engine.py; these tests pin the HTTP contract, including the
exact "DETR unavailable" detail the frontend displays verbatim.
"""
from __future__ import annotations

from io import BytesIO

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

import routers.recognition as recognition_router
from main import app
from recognition.engines import detr_gesture_engine

client = TestClient(app)
EVALUATION_SUMMARY = {
    "model_version": "fixture_model",
    "trained_classes": ["hello", "thank_you", "i_love_you", "stop", "good", "okay"],
    "shippable_classes": ["hello", "thank_you", "i_love_you"],
    "recommended_threshold": 0.6,
    "evaluation_date": "2026-07-09T00:00:00+00:00",
    "negative_false_positive_rate": 0.02,
    "limitations": ["small fixture"],
}


def jpeg_bytes(width: int = 64, height: int = 64) -> bytes:
    buffer = BytesIO()
    Image.new("RGB", (width, height), (12, 40, 80)).save(buffer, "JPEG")
    return buffer.getvalue()


def post_frame(body: bytes):
    return client.post(
        "/api/recognition/detr/frame",
        content=body,
        headers={"Content-Type": "image/jpeg"},
    )


def test_capabilities_lists_engines_and_reports_detr_unavailable_by_default():
    response = client.get("/api/recognition/capabilities")
    assert response.status_code == 200
    engines = response.json()["engines"]
    assert engines["landmark"]["available"] is True
    assert engines["rule_gesture"]["available"] is True
    # both env flags default false -> disabled state with the exact prefix
    assert engines["detr"]["available"] is False
    assert engines["detr"]["reason"].startswith("DETR unavailable")


class AvailableFakeEngine:
    """Passes the route's availability gate; body validation runs next."""

    def __init__(self, detections=None):
        self._detections = detections or []

    def status(self):
        return {
            "available": True,
            "reason": None,
            "engine": "detr",
            "evaluation": EVALUATION_SUMMARY,
        }

    def evaluation_summary(self):
        return EVALUATION_SUMMARY

    def predict_frame(self, image):
        return list(self._detections)


def mock_available_engine(monkeypatch, detections=None):
    engine = AvailableFakeEngine(detections)
    monkeypatch.setattr(detr_gesture_engine, "get_engine", lambda: engine)
    return engine


def test_frame_returns_503_detr_unavailable_when_flags_off():
    # Availability is checked BEFORE the body is read or decoded: a
    # disabled deployment never processes uploaded frame bytes -- even
    # undecodable garbage gets the 503, not a decode error.
    for body in (jpeg_bytes(), b"definitely not a jpeg", b""):
        response = post_frame(body)
        assert response.status_code == 503
        assert response.json()["detail"].startswith("DETR unavailable")


def test_frame_rejects_undecodable_body(monkeypatch):
    mock_available_engine(monkeypatch)
    response = post_frame(b"definitely not a jpeg")
    assert response.status_code == 422
    assert "not a decodable image" in response.json()["detail"]


def test_frame_rejects_empty_body(monkeypatch):
    mock_available_engine(monkeypatch)
    response = post_frame(b"")
    assert response.status_code == 422


def test_frame_rejects_oversized_dimensions(monkeypatch):
    mock_available_engine(monkeypatch)
    # decodes fine but 3000px wide > the 1920px default limit; rejected on
    # declared dimensions before full pixel decode
    response = post_frame(jpeg_bytes(width=3000, height=64))
    assert response.status_code == 422
    assert "exceeds the 1920px limit" in response.json()["detail"]


def test_frame_rejects_oversized_body(monkeypatch):
    mock_available_engine(monkeypatch)
    monkeypatch.setattr(recognition_router, "MAX_FRAME_BYTES", 10)
    response = post_frame(jpeg_bytes())
    assert response.status_code == 413


def test_frame_success_with_mocked_engine(monkeypatch):
    class FakeEngine(AvailableFakeEngine):
        def predict_frame(self, image):
            assert isinstance(image, np.ndarray)
            assert image.dtype == np.uint8 and image.ndim == 3
            return [
                {
                    "label": "THANK YOU",
                    "type": "gesture",
                    "confidence": 0.91,
                    "bbox": [0.5, 0.5, 0.2, 0.2],
                    "engine": "detr",
                    "inference_ms": 12.3,
                }
            ]

    monkeypatch.setattr(detr_gesture_engine, "get_engine", lambda: FakeEngine())
    response = post_frame(jpeg_bytes())
    assert response.status_code == 200
    payload = response.json()
    assert payload["engine"] == "detr"
    assert payload["count"] == 1
    detection = payload["detections"][0]
    assert set(detection) == {"label", "type", "confidence", "bbox", "engine", "inference_ms"}
    assert detection["label"] == "THANK YOU"


def test_capabilities_reflects_mocked_available_engine(monkeypatch):
    class FakeEngine:
        def status(self):
            return {
                "available": True,
                "reason": None,
                "engine": "detr",
                "evaluation": EVALUATION_SUMMARY,
            }

    monkeypatch.setattr(detr_gesture_engine, "get_engine", lambda: FakeEngine())
    response = client.get("/api/recognition/capabilities")
    detr = response.json()["engines"]["detr"]
    assert detr["available"] is True
    assert detr["evaluation"]["shippable_classes"] == ["hello", "thank_you", "i_love_you"]
    assert detr["evaluation"]["recommended_threshold"] == 0.6


def test_evaluation_endpoint_returns_summary_when_available(monkeypatch):
    mock_available_engine(monkeypatch)
    response = client.get("/api/recognition/detr/evaluation")
    assert response.status_code == 200
    assert response.json() == EVALUATION_SUMMARY


def test_evaluation_endpoint_returns_503_when_unavailable(monkeypatch):
    class UnavailableFakeEngine:
        def status(self):
            return {
                "available": False,
                "reason": "DETR unavailable: evaluation report not found",
                "engine": "detr",
                "evaluation": None,
            }

    monkeypatch.setattr(detr_gesture_engine, "get_engine", lambda: UnavailableFakeEngine())
    response = client.get("/api/recognition/detr/evaluation")
    assert response.status_code == 503
    assert response.json()["detail"].startswith("DETR unavailable")
