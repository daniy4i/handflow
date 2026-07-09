"""
Malformed/invalid landmark payload handling — both at the unit level
(model.predictor.HandFlowPredictor.raw_landmarks) and the WebSocket
integration level (/ws/translate must never crash or drop the connection
no matter what shape of "landmarks" it receives).
"""
from __future__ import annotations

import json
import math

import pytest
from fastapi.testclient import TestClient

from main import app
from model.predictor import predictor
from tests.test_predictor import to_landmark_dicts
from tests.test_gesture_rules import STOP_LANDMARKS

client = TestClient(app)

VALID_LANDMARKS = to_landmark_dicts(STOP_LANDMARKS)


# ---------------------------------------------------------------------------
# Unit level: HandFlowPredictor.raw_landmarks
# ---------------------------------------------------------------------------


def test_raw_landmarks_accepts_exactly_21_points():
    result = predictor.raw_landmarks(VALID_LANDMARKS)
    assert result.shape == (21, 3)


@pytest.mark.parametrize("count", [0, 1, 3, 20, 22, 21 * 2])
def test_raw_landmarks_rejects_wrong_point_count(count):
    wrong_count = VALID_LANDMARKS[:count] if count <= 21 else VALID_LANDMARKS + VALID_LANDMARKS[: count - 21]

    with pytest.raises(ValueError, match="Expected 21 hand landmarks"):
        predictor.raw_landmarks(wrong_count)


def test_raw_landmarks_rejects_empty_list():
    with pytest.raises(ValueError, match="Expected 21 hand landmarks"):
        predictor.raw_landmarks([])


def test_raw_landmarks_defaults_missing_coordinate_keys_to_zero():
    # A point missing "z" (or any key) shouldn't crash — .get(key, 0.0)
    # covers this deliberately, since a slightly malformed single point
    # from a flaky client is more useful handled than dropped entirely.
    points = [{"x": 0.1, "y": 0.2} for _ in range(21)]

    result = predictor.raw_landmarks(points)

    assert result.shape == (21, 3)
    assert (result[:, 2] == 0.0).all()


def test_raw_landmarks_rejects_non_numeric_coordinates():
    points = [{"x": "not-a-number", "y": 0.0, "z": 0.0}] + VALID_LANDMARKS[1:]

    with pytest.raises((ValueError, TypeError)):
        predictor.raw_landmarks(points)


def test_raw_landmarks_rejects_non_dict_points():
    # A hand shape where the "points" are plain numbers instead of
    # {x, y, z} objects — a plausible malformed-client payload shape.
    points = [1.0] * 21

    with pytest.raises(AttributeError):
        predictor.raw_landmarks(points)


@pytest.mark.parametrize("bad_value", [math.nan, math.inf, -math.inf])
def test_raw_landmarks_rejects_non_finite_coordinates(bad_value):
    points = [{"x": bad_value, "y": 0.0, "z": 0.0}] + VALID_LANDMARKS[1:]

    with pytest.raises(ValueError, match="finite"):
        predictor.raw_landmarks(points)


# ---------------------------------------------------------------------------
# WebSocket integration level: /ws/translate must degrade gracefully, never
# crash the connection, for any of the above malformed shapes. Each "hand"
# below is wrapped with a handedness tag, since that's the actual wire
# format now (see routers/translate.py's _extract_hands).
# ---------------------------------------------------------------------------


def _send_and_receive(hand_landmarks, mode: str = "spelling"):
    with client.websocket_connect(f"/ws/translate?mode={mode}") as websocket:
        websocket.send_json(
            {
                "hands": [{"handedness": "Right", "landmarks": hand_landmarks}],
                "mode": mode,
                "timestamp": 0,
            }
        )
        return websocket.receive_json()


def test_ws_survives_wrong_feature_length():
    response = _send_and_receive(VALID_LANDMARKS[:5])

    assert response["hands"]["Right"]["type"] == "none"
    assert response["hands"]["Right"]["prediction"] == ""


def test_ws_survives_too_many_points():
    response = _send_and_receive(VALID_LANDMARKS + VALID_LANDMARKS)

    assert response["hands"]["Right"]["type"] == "none"


def test_ws_survives_hands_field_missing_entirely():
    with client.websocket_connect("/ws/translate?mode=spelling") as websocket:
        websocket.send_json({"mode": "spelling", "timestamp": 0})
        response = websocket.receive_json()

    assert response["hands"] == {}
    assert response["hand_count"] == 0
    assert response["active_hand"] is None


@pytest.mark.parametrize("bad_hands", [None, "not-a-list", 42, {"hands": "nope"}, True])
def test_ws_survives_hands_as_wrong_top_level_type(bad_hands):
    with client.websocket_connect("/ws/translate?mode=spelling") as websocket:
        websocket.send_json({"hands": bad_hands, "mode": "spelling", "timestamp": 0})
        response = websocket.receive_json()

    assert response["hands"] == {}
    assert response["hand_count"] == 0

    # The connection itself must still be usable afterward.
    with client.websocket_connect("/ws/translate?mode=spelling") as websocket:
        websocket.send_json(
            {
                "hands": [{"handedness": "Right", "landmarks": VALID_LANDMARKS}],
                "mode": "spelling",
                "timestamp": 0,
            }
        )
        response = websocket.receive_json()
    assert "error" not in response


def test_ws_survives_a_hand_of_non_dict_points():
    response = _send_and_receive([1.0] * 21)

    assert response["hands"]["Right"]["type"] == "none"


def test_ws_survives_non_numeric_coordinate_values():
    malformed_hand = [{"x": "abc", "y": 0.0, "z": 0.0}] + VALID_LANDMARKS[1:]

    response = _send_and_receive(malformed_hand)

    assert response["hands"]["Right"]["type"] == "none"


def test_ws_survives_nan_and_infinity_coordinates():
    # Python's json module accepts NaN/Infinity/-Infinity as an extension by
    # default (both encoding and decoding) — a client (malicious or buggy)
    # could send these even though strict JSON forbids them. They must not
    # produce a crash or an unhandled NaN propagating into the response.
    # json.dumps encodes NaN/Infinity as the bare (non-standard but
    # Python-parseable) tokens NaN/Infinity/-Infinity by default.
    nan_hand = [{"x": math.nan, "y": math.inf, "z": -math.inf}] + VALID_LANDMARKS[1:]
    payload = json.dumps(
        {
            "hands": [{"handedness": "Right", "landmarks": nan_hand}],
            "mode": "spelling",
            "timestamp": 0,
        }
    )

    with client.websocket_connect("/ws/translate?mode=spelling") as websocket:
        websocket.send_text(payload)
        response = websocket.receive_json()

    # raw_landmarks' finite-value guard rejects this before any inference
    # runs, so this always degrades to an empty prediction — never a NaN
    # confidence or prediction silently propagating to the client.
    assert response["hands"]["Right"]["type"] == "none"
    assert response["hands"]["Right"]["prediction"] == ""
