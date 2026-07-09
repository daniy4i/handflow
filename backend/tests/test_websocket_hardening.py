"""
Tests for the /ws/translate WebSocket handler's resilience: a malformed
frame must never kill the connection or crash the server — it should log
the problem, tell the client, and keep processing subsequent frames.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from main import app
from tests.test_gesture_rules import STOP_LANDMARKS
from tests.test_predictor import to_landmark_dicts

client = TestClient(app)


def test_survives_invalid_json_and_keeps_processing_frames():
    with client.websocket_connect("/ws/translate?mode=spelling") as websocket:
        websocket.send_text("not valid json {{{")
        error_response = websocket.receive_json()
        assert error_response["type"] == "error"

        # The connection must still be usable afterward — send a normal,
        # well-formed frame and confirm it gets a real response, not
        # another error.
        websocket.send_json({"hands": [], "mode": "spelling", "timestamp": 0})
        response = websocket.receive_json()
        assert response["hand_count"] == 0
        assert response["hands"] == {}
        assert response["active_hand"] is None
        assert response["frame_id"] == 1


def test_survives_a_non_object_json_payload():
    with client.websocket_connect("/ws/translate?mode=spelling") as websocket:
        websocket.send_json([1, 2, 3])  # valid JSON, but not an object
        error_response = websocket.receive_json()
        assert error_response["type"] == "error"

        websocket.send_json({"hands": [], "mode": "spelling", "timestamp": 0})
        response = websocket.receive_json()
        assert response["hand_count"] == 0


def test_error_messages_do_not_leak_internal_details():
    with client.websocket_connect("/ws/translate?mode=spelling") as websocket:
        websocket.send_text("{broken")
        error_response = websocket.receive_json()

        # Generic, safe message only — no raw parser exception text,
        # stack trace, or file paths.
        assert "Expecting" not in error_response["error"]  # a raw json.JSONDecodeError message
        assert ".py" not in error_response["error"]
        assert "Traceback" not in error_response["error"]


def test_no_hand_frame_returns_no_hands_without_crashing():
    with client.websocket_connect("/ws/translate?mode=spelling") as websocket:
        websocket.send_json({"hands": [], "mode": "spelling", "timestamp": 0})
        response = websocket.receive_json()

        assert response["hands"] == {}
        assert response["hand_count"] == 0
        assert response["active_hand"] is None
        assert response["frame_id"] == 1
        assert response["mode"] == "spelling"


def test_malformed_single_hand_landmarks_falls_back_to_none_prediction():
    with client.websocket_connect("/ws/translate?mode=spelling") as websocket:
        # A "hand" with only 3 points instead of the required 21 — this
        # must be caught inside the router's per-hand try/except and
        # degrade that hand to an empty prediction, not propagate and kill
        # the frame (or the other hand, if one were present).
        websocket.send_json(
            {
                "hands": [
                    {
                        "handedness": "Right",
                        "landmarks": [{"x": 0.1, "y": 0.1, "z": 0.0}] * 3,
                    }
                ],
                "mode": "spelling",
                "timestamp": 0,
            }
        )
        response = websocket.receive_json()

        # The hand was present (camera saw something) even though it
        # couldn't be classified — hand_count reflects presence, not
        # classification success.
        assert response["hand_count"] == 1
        assert response["hands"]["Right"]["type"] == "none"
        assert response["hands"]["Right"]["prediction"] == ""


def test_hand_with_missing_or_invalid_handedness_is_dropped():
    with client.websocket_connect("/ws/translate?mode=spelling") as websocket:
        websocket.send_json(
            {
                "hands": [
                    {"handedness": "Sideways", "landmarks": to_landmark_dicts(STOP_LANDMARKS)},
                    {"landmarks": to_landmark_dicts(STOP_LANDMARKS)},
                ],
                "mode": "spelling",
                "timestamp": 0,
            }
        )
        response = websocket.receive_json()

        assert response["hand_count"] == 0
        assert response["hands"] == {}


def test_duplicate_handedness_keeps_only_one_entry():
    with client.websocket_connect("/ws/translate?mode=spelling") as websocket:
        websocket.send_json(
            {
                "hands": [
                    {"handedness": "Left", "landmarks": to_landmark_dicts(STOP_LANDMARKS)},
                    {"handedness": "Left", "landmarks": to_landmark_dicts(STOP_LANDMARKS)},
                ],
                "mode": "spelling",
                "timestamp": 0,
            }
        )
        response = websocket.receive_json()

        assert response["hand_count"] == 1
        assert set(response["hands"].keys()) == {"Left"}


def test_mode_from_query_param_is_locked_regardless_of_frame_payload():
    with client.websocket_connect("/ws/translate?mode=gesture") as websocket:
        # Frame claims "spelling", but the connection was opened with
        # mode=gesture in the query string, which must win.
        websocket.send_json({"hands": [], "mode": "spelling", "timestamp": 0})
        response = websocket.receive_json()

        assert response["mode"] == "gesture"


def test_rapid_frames_are_throttled_to_bound_inference_compute():
    # Unlike the HTTP AI endpoints, this WebSocket has no slowapi rate
    # limit — a non-browser client could otherwise blast frames as fast as
    # possible and force unbounded real PyTorch inference calls on a single
    # connection. Sending two real-hand frames back-to-back (no delay, well
    # under the 60fps floor) must not run inference twice.
    hands = [{"handedness": "Right", "landmarks": to_landmark_dicts(STOP_LANDMARKS)}]

    with client.websocket_connect("/ws/translate?mode=spelling") as websocket:
        websocket.send_json({"hands": hands, "mode": "spelling", "timestamp": 0})
        first_response = websocket.receive_json()

        websocket.send_json({"hands": hands, "mode": "spelling", "timestamp": 0})
        second_response = websocket.receive_json()

    assert first_response["hands"]["Right"]["type"] != "none"
    # The hand was still present (hand_count=1) even though the second
    # frame's inference was skipped by the rate cap.
    assert second_response["hand_count"] == 1
    assert second_response["hands"]["Right"]["type"] == "none"
    assert second_response["hands"]["Right"]["prediction"] == ""


def test_two_hands_are_both_classified_independently():
    hands = [
        {"handedness": "Left", "landmarks": to_landmark_dicts(STOP_LANDMARKS)},
        {"handedness": "Right", "landmarks": to_landmark_dicts(STOP_LANDMARKS)},
    ]

    with client.websocket_connect("/ws/translate?mode=spelling") as websocket:
        websocket.send_json({"hands": hands, "mode": "spelling", "timestamp": 0})
        response = websocket.receive_json()

    assert response["hand_count"] == 2
    assert set(response["hands"].keys()) == {"Left", "Right"}
    assert response["hands"]["Left"]["type"] != "none"
    assert response["hands"]["Right"]["type"] != "none"
    assert response["active_hand"] in {"Left", "Right"}
