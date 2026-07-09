"""
Tests for the ensemble in model/predictor.py: GestureRules (geometric
gesture heuristics) always runs first; HandFlowNet (the letter classifier)
only runs when the gesture signal doesn't already conclusively determine
the frame's output on its own (see _nn_would_be_redundant). See
predictor.py's module docstring and HandFlowPredictor.predict() for the
override/warning/suggestion thresholds these tests pin down.
"""
from __future__ import annotations

import numpy as np
import pytest

from model.predictor import SessionAccuracyTracker, predictor
from tests.test_gesture_rules import STOP_LANDMARKS


def to_landmark_dicts(flat: np.ndarray) -> list[dict[str, float]]:
    points = flat.reshape(21, 3)
    return [{"x": float(x), "y": float(y), "z": float(z)} for x, y, z in points]


@pytest.fixture
def stop_gesture_landmarks() -> list[dict[str, float]]:
    return to_landmark_dicts(STOP_LANDMARKS)


def _fake_nn_result(prediction: str, confidence: float) -> dict[str, object]:
    return {
        "prediction": prediction,
        "confidence": confidence,
        "top_3": [{"label": prediction, "confidence": confidence}],
    }


def _fake_gesture_result(word: str, confidence: float) -> dict[str, object]:
    return {
        "word": word.lower(),
        "confidence": confidence,
        "type": "word",
        "synonyms": [],
        "category": "gesture",
    }


class TestGestureRulesAlwaysRunFirst:
    def test_spelling_mode_still_invokes_gesture_classification(
        self, monkeypatch, stop_gesture_landmarks
    ):
        """
        GestureRules runs unconditionally, every frame, regardless of mode
        -- it's what decides whether HandFlowNet is even worth calling.
        """
        calls: list[object] = []
        monkeypatch.setattr(
            predictor.gesture_rules,
            "classify",
            lambda landmarks: calls.append(landmarks) or None,
        )

        predictor.predict(stop_gesture_landmarks, mode="spelling")

        assert len(calls) == 1

    def test_letter_classifier_still_runs_when_gesture_signal_is_inconclusive(
        self, monkeypatch, stop_gesture_landmarks
    ):
        """
        Below GESTURE_FIRE_CONFIDENCE, gesture mode's output isn't
        conclusively determined by the gesture signal alone -- the letter
        classifier is still needed to detect a competing confident-letter
        signal (see TestGestureModeSuggestsSpelling's "does not suggest"
        test), so it must not be skipped here.
        """
        calls: list[object] = []
        original_predict = predictor.inference.predict

        def tracking_predict(*args, **kwargs):
            calls.append(args)
            return original_predict(*args, **kwargs)

        monkeypatch.setattr(predictor.inference, "predict", tracking_predict)
        monkeypatch.setattr(
            predictor.gesture_rules, "classify", lambda *_: _fake_gesture_result("GOOD", 0.72)
        )

        predictor.predict(stop_gesture_landmarks, mode="gesture")

        assert len(calls) == 1

    def test_letter_classifier_is_skipped_when_gesture_fires_in_gesture_mode(
        self, monkeypatch, stop_gesture_landmarks
    ):
        calls: list[object] = []
        original_predict = predictor.inference.predict

        def tracking_predict(*args, **kwargs):
            calls.append(args)
            return original_predict(*args, **kwargs)

        monkeypatch.setattr(predictor.inference, "predict", tracking_predict)
        monkeypatch.setattr(
            predictor.gesture_rules, "classify", lambda *_: _fake_gesture_result("STOP", 0.90)
        )

        result = predictor.predict(stop_gesture_landmarks, mode="gesture")

        assert len(calls) == 0
        assert result["type"] == "word"
        assert result["ensemble"]["nn_prediction"] is None
        assert result["ensemble"]["nn_confidence"] is None

    def test_letter_classifier_always_runs_in_spelling_mode_even_when_gesture_clears_override_floor(
        self, monkeypatch, stop_gesture_landmarks
    ):
        """
        Unlike gesture mode, a gesture clearing its own fixed confidence
        floor is no longer enough on its own to decide the outcome in
        spelling mode -- _predict_spelling now weighs it against
        nn_confidence (see TestSpellingModeOverride), so that value must
        actually be computed, not skipped as "redundant".
        """
        calls: list[object] = []
        original_predict = predictor.inference.predict

        def tracking_predict(*args, **kwargs):
            calls.append(args)
            return original_predict(*args, **kwargs)

        monkeypatch.setattr(predictor.inference, "predict", tracking_predict)
        monkeypatch.setattr(
            predictor.gesture_rules, "classify", lambda *_: _fake_gesture_result("GOOD", 0.90)
        )

        predictor.predict(stop_gesture_landmarks, mode="spelling")

        assert len(calls) == 1


class TestSpellingModeOverride:
    def test_high_confidence_gesture_overrides_a_low_confidence_letter(
        self, monkeypatch, stop_gesture_landmarks
    ):
        calls: list[object] = []
        monkeypatch.setattr(
            predictor.inference, "predict", lambda *args: calls.append(args) or _fake_nn_result("Z", 0.7)
        )
        monkeypatch.setattr(
            predictor.gesture_rules, "classify", lambda *_: _fake_gesture_result("GOOD", 0.90)
        )

        result = predictor.predict(stop_gesture_landmarks, mode="spelling")

        assert result["type"] == "word"
        assert result["prediction"] == "GOOD"
        assert result["ensemble"]["override_applied"] is True
        # HandFlowNet now always runs in spelling mode: its confidence is a
        # required input to the override decision (0.90 > 0.7 here), not a
        # value that can be skipped and discarded. The ensemble reports the
        # real computed value, not a stale/fake placeholder.
        assert len(calls) == 1
        assert result["ensemble"]["nn_prediction"] == "Z"
        assert result["ensemble"]["nn_confidence"] == 0.7
        assert "gesture_warning" not in result

    def test_very_confident_letter_beats_a_barely_qualifying_gesture_override(
        self, monkeypatch, stop_gesture_landmarks
    ):
        """
        The actual bug this session found: HandFlowNet at 95% confidence on
        a real, correct "S" was routinely losing to GestureRules' fixed
        ~0.86-0.90 "YES" score (YES's closed-fist handshape is
        geometrically identical to ASL S) purely because that fixed score
        cleared GESTURE_OVERRIDE_CONFIDENCE -- nn_confidence was never
        weighed at all. A 95%-confident letter must now beat an
        86%-confident gesture match.
        """
        monkeypatch.setattr(
            predictor.inference, "predict", lambda *_: _fake_nn_result("S", 0.95)
        )
        monkeypatch.setattr(
            predictor.gesture_rules, "classify", lambda *_: _fake_gesture_result("YES", 0.86)
        )

        result = predictor.predict(stop_gesture_landmarks, mode="spelling")

        assert result["type"] == "letter"
        assert result["prediction"] == "S"
        assert result["ensemble"]["override_applied"] is False
        # Still a near-miss worth surfacing as a hint, even though it lost.
        assert result["gesture_warning"] == "YES"
        assert result["gesture_conf"] == 0.86

    def test_gesture_still_wins_when_it_is_more_confident_than_the_letter(
        self, monkeypatch, stop_gesture_landmarks
    ):
        """
        The comparison genuinely goes both ways -- a gesture that clears
        its own floor AND is more confident than HandFlowNet's letter guess
        for this exact frame still overrides, same as before the fix.
        """
        monkeypatch.setattr(
            predictor.inference, "predict", lambda *_: _fake_nn_result("S", 0.90)
        )
        monkeypatch.setattr(
            predictor.gesture_rules, "classify", lambda *_: _fake_gesture_result("YES", 0.99)
        )

        result = predictor.predict(stop_gesture_landmarks, mode="spelling")

        assert result["type"] == "word"
        assert result["prediction"] == "YES"
        assert result["ensemble"]["override_applied"] is True

    def test_gesture_at_exactly_the_override_boundary_does_not_override(
        self, monkeypatch, stop_gesture_landmarks
    ):
        # Spec is "> 0.85" overrides -- exactly 0.85 must fall into the
        # warning bucket instead, not override.
        monkeypatch.setattr(
            predictor.inference, "predict", lambda *_: _fake_nn_result("Z", 0.7)
        )
        monkeypatch.setattr(
            predictor.gesture_rules, "classify", lambda *_: _fake_gesture_result("STOP", 0.85)
        )

        result = predictor.predict(stop_gesture_landmarks, mode="spelling")

        assert result["type"] == "letter"
        assert result["ensemble"]["override_applied"] is False
        assert result["gesture_warning"] == "STOP"

    def test_mid_confidence_gesture_attaches_a_warning_without_overriding(
        self, monkeypatch, stop_gesture_landmarks
    ):
        monkeypatch.setattr(
            predictor.inference, "predict", lambda *_: _fake_nn_result("N", 0.6)
        )
        monkeypatch.setattr(
            predictor.gesture_rules, "classify", lambda *_: _fake_gesture_result("GOOD", 0.72)
        )

        result = predictor.predict(stop_gesture_landmarks, mode="spelling")

        assert result["type"] == "letter"
        assert result["prediction"] == "N"
        assert result["ensemble"]["override_applied"] is False
        assert result["gesture_warning"] == "GOOD"
        assert result["gesture_conf"] == 0.72

    def test_low_confidence_gesture_is_ignored_entirely(self, monkeypatch, stop_gesture_landmarks):
        monkeypatch.setattr(
            predictor.inference, "predict", lambda *_: _fake_nn_result("N", 0.6)
        )
        monkeypatch.setattr(
            predictor.gesture_rules, "classify", lambda *_: _fake_gesture_result("GOOD", 0.5)
        )

        result = predictor.predict(stop_gesture_landmarks, mode="spelling")

        assert result["type"] == "letter"
        assert "gesture_warning" not in result
        assert result["ensemble"]["gesture_confidence"] == 0.5

    def test_no_gesture_detected_at_all(self, monkeypatch, stop_gesture_landmarks):
        monkeypatch.setattr(
            predictor.inference, "predict", lambda *_: _fake_nn_result("A", 0.95)
        )
        monkeypatch.setattr(predictor.gesture_rules, "classify", lambda *_: None)

        result = predictor.predict(stop_gesture_landmarks, mode="spelling")

        assert result["type"] == "letter"
        assert result["prediction"] == "A"
        assert result["ensemble"]["gesture_prediction"] is None
        assert result["ensemble"]["gesture_confidence"] is None
        assert "gesture_warning" not in result


class TestGestureModeSuggestsSpelling:
    def test_confirmed_gesture_fires_normally(self, monkeypatch, stop_gesture_landmarks):
        monkeypatch.setattr(
            predictor.inference, "predict", lambda *_: _fake_nn_result("N", 0.5)
        )
        monkeypatch.setattr(
            predictor.gesture_rules, "classify", lambda *_: _fake_gesture_result("STOP", 0.85)
        )

        result = predictor.predict(stop_gesture_landmarks, mode="gesture")

        assert result["type"] == "word"
        assert result["prediction"] == "STOP"

    def test_high_confidence_letter_with_no_gesture_suggests_switching_modes(
        self, monkeypatch, stop_gesture_landmarks
    ):
        monkeypatch.setattr(
            predictor.inference, "predict", lambda *_: _fake_nn_result("A", 0.97)
        )
        monkeypatch.setattr(predictor.gesture_rules, "classify", lambda *_: None)

        result = predictor.predict(stop_gesture_landmarks, mode="gesture")

        assert result["type"] == "letter_in_gesture_mode"
        assert result["prediction"] == "A"
        assert result["confidence"] == 0.97

    def test_high_confidence_letter_but_competing_gesture_signal_does_not_suggest(
        self, monkeypatch, stop_gesture_landmarks
    ):
        # A gesture that didn't quite fire (below GESTURE_FIRE_CONFIDENCE)
        # but is still a real signal (above the hint floor) should block the
        # "switch to spelling" suggestion -- it's ambiguous, not clean.
        monkeypatch.setattr(
            predictor.inference, "predict", lambda *_: _fake_nn_result("A", 0.97)
        )
        monkeypatch.setattr(
            predictor.gesture_rules, "classify", lambda *_: _fake_gesture_result("GOOD", 0.72)
        )

        result = predictor.predict(stop_gesture_landmarks, mode="gesture")

        assert result["type"] == "none"

    def test_low_confidence_letter_and_no_gesture_returns_none(
        self, monkeypatch, stop_gesture_landmarks
    ):
        monkeypatch.setattr(
            predictor.inference, "predict", lambda *_: _fake_nn_result("A", 0.5)
        )
        monkeypatch.setattr(predictor.gesture_rules, "classify", lambda *_: None)

        result = predictor.predict(stop_gesture_landmarks, mode="gesture")

        assert result["type"] == "none"
        assert result["prediction"] == ""


class TestEnsembleContract:
    def test_ensemble_block_present_in_every_mode(self, monkeypatch, stop_gesture_landmarks):
        monkeypatch.setattr(
            predictor.inference, "predict", lambda *_: _fake_nn_result("A", 0.6)
        )
        monkeypatch.setattr(predictor.gesture_rules, "classify", lambda *_: None)

        for mode in ("spelling", "gesture"):
            result = predictor.predict(stop_gesture_landmarks, mode=mode)
            ensemble = result["ensemble"]
            assert set(ensemble) == {
                "nn_prediction",
                "nn_confidence",
                "gesture_prediction",
                "gesture_confidence",
                "override_applied",
            }

    def test_inference_ms_and_no_frame_id_or_mode_from_predict_itself(
        self, stop_gesture_landmarks
    ):
        # frame_id/mode are stamped on by routers/translate.py, not by
        # predict() -- predict() doesn't know about the connection.
        result = predictor.predict(stop_gesture_landmarks, mode="spelling")
        assert "inference_ms" in result
        assert "frame_id" not in result
        assert "mode" not in result

    def test_not_loaded_returns_a_safe_fallback(self, monkeypatch, stop_gesture_landmarks):
        monkeypatch.setattr(predictor, "inference", None)

        result = predictor.predict(stop_gesture_landmarks, mode="spelling")

        assert result["type"] == "none"
        assert result["ensemble"] == {
            "nn_prediction": None,
            "nn_confidence": None,
            "gesture_prediction": None,
            "gesture_confidence": None,
            "override_applied": False,
        }


class TestPredictMany:
    def test_batches_two_hands_into_one_inference_call(self, monkeypatch, stop_gesture_landmarks):
        calls: list[int] = []
        original_predict_batch = predictor.inference.predict_batch

        def tracking_predict_batch(items):
            calls.append(len(items))
            return original_predict_batch(items)

        monkeypatch.setattr(predictor.inference, "predict_batch", tracking_predict_batch)

        result = predictor.predict_many(
            [("Left", stop_gesture_landmarks), ("Right", stop_gesture_landmarks)],
            mode="spelling",
        )

        assert calls == [2]  # exactly one call, batching both hands' features
        assert set(result.keys()) == {"Left", "Right"}

    def test_matches_calling_predict_once_per_hand(self, stop_gesture_landmarks):
        many_result = predictor.predict_many(
            [("Left", stop_gesture_landmarks), ("Right", stop_gesture_landmarks)],
            mode="spelling",
        )
        single_left = predictor.predict(stop_gesture_landmarks, mode="spelling")
        single_right = predictor.predict(stop_gesture_landmarks, mode="spelling")

        # inference_ms is deliberately excluded from the comparison --
        # predict_many divides the batch's total wall-clock time evenly
        # across hands, which will never exactly equal predict()'s own
        # independently-measured wall-clock time.
        for label, single in (("Left", single_left), ("Right", single_right)):
            many = {k: v for k, v in many_result[label].items() if k != "inference_ms"}
            solo = {k: v for k, v in single.items() if k != "inference_ms"}
            assert many == solo

    def test_malformed_hand_does_not_affect_the_other_hand(self, stop_gesture_landmarks):
        malformed = stop_gesture_landmarks[:5]  # wrong point count

        result = predictor.predict_many(
            [("Left", malformed), ("Right", stop_gesture_landmarks)],
            mode="spelling",
        )

        assert result["Left"]["type"] == "none"
        assert result["Right"]["type"] != "none"

    def test_empty_hands_list_returns_empty_dict(self):
        assert predictor.predict_many([], mode="spelling") == {}

    def test_not_loaded_returns_empty_for_every_hand(self, monkeypatch, stop_gesture_landmarks):
        monkeypatch.setattr(predictor, "inference", None)

        result = predictor.predict_many(
            [("Left", stop_gesture_landmarks), ("Right", stop_gesture_landmarks)],
            mode="spelling",
        )

        assert result["Left"]["type"] == "none"
        assert result["Right"]["type"] == "none"


class TestPredictManySelectiveBatching:
    """
    predict_many runs GestureRules for every hand first, then only batches
    the hands that still need HandFlowNet (see
    HandFlowPredictor._nn_would_be_redundant) -- these tests pin down that
    the batch shrinks (or disappears) exactly when it should, per hand,
    independent of what the other hand in the same frame needs.

    This selective skip is Gesture-Mode-only: a fired gesture there wins
    regardless of the letter signal by design, so the letter is genuinely
    irrelevant. In Spelling Mode, _predict_spelling now weighs
    gesture_confidence against nn_confidence (see TestSpellingModeOverride),
    so nn_confidence is always a required input and every valid hand is
    always batched -- see TestSpellingModeAlwaysBatchesEveryHand below.
    """

    def test_only_the_hand_needing_the_net_is_batched_in_gesture_mode(
        self, monkeypatch, stop_gesture_landmarks
    ):
        batch_sizes: list[int] = []
        original_predict_batch = predictor.inference.predict_batch

        def tracking_predict_batch(items):
            batch_sizes.append(len(items))
            return original_predict_batch(items)

        monkeypatch.setattr(predictor.inference, "predict_batch", tracking_predict_batch)

        # Left's gesture conclusively fires (>0.75, the gesture-mode fire
        # threshold); Right has no gesture at all and still needs the
        # letter classifier.
        responses = iter([_fake_gesture_result("STOP", 0.90), None])
        monkeypatch.setattr(predictor.gesture_rules, "classify", lambda *_: next(responses))

        result = predictor.predict_many(
            [("Left", stop_gesture_landmarks), ("Right", stop_gesture_landmarks)],
            mode="gesture",
        )

        assert batch_sizes == [1]  # only Right's features went through the net
        assert result["Left"]["type"] == "word"
        assert result["Left"]["ensemble"]["nn_prediction"] is None
        assert result["Right"]["ensemble"]["nn_prediction"] is not None

    def test_predict_batch_is_never_called_when_every_hand_fires_in_gesture_mode(
        self, monkeypatch, stop_gesture_landmarks
    ):
        batch_calls: list[int] = []
        monkeypatch.setattr(
            predictor.inference,
            "predict_batch",
            lambda items: batch_calls.append(len(items)) or [],
        )
        monkeypatch.setattr(
            predictor.gesture_rules, "classify", lambda *_: _fake_gesture_result("STOP", 0.90)
        )

        result = predictor.predict_many(
            [("Left", stop_gesture_landmarks), ("Right", stop_gesture_landmarks)],
            mode="gesture",
        )

        assert batch_calls == []  # predict_batch not called at all, not even with an empty list
        assert result["Left"]["type"] == "word"
        assert result["Right"]["type"] == "word"


class TestSpellingModeAlwaysBatchesEveryHand:
    """
    Companion to TestPredictManySelectiveBatching: pins down that Spelling
    Mode deliberately does NOT get the same skip, for every hand, even one
    whose gesture confidence clears GESTURE_OVERRIDE_CONFIDENCE -- see
    _nn_would_be_redundant and _predict_spelling's nn_confidence comparison.
    """

    def test_every_valid_hand_is_batched_regardless_of_gesture_confidence(
        self, monkeypatch, stop_gesture_landmarks
    ):
        batch_sizes: list[int] = []
        original_predict_batch = predictor.inference.predict_batch

        def tracking_predict_batch(items):
            batch_sizes.append(len(items))
            return original_predict_batch(items)

        monkeypatch.setattr(predictor.inference, "predict_batch", tracking_predict_batch)
        responses = iter([_fake_gesture_result("GOOD", 0.90), None])
        monkeypatch.setattr(predictor.gesture_rules, "classify", lambda *_: next(responses))

        result = predictor.predict_many(
            [("Left", stop_gesture_landmarks), ("Right", stop_gesture_landmarks)],
            mode="spelling",
        )

        assert batch_sizes == [2]  # both hands went through the net, not just Right
        assert result["Left"]["ensemble"]["nn_prediction"] is not None
        assert result["Right"]["ensemble"]["nn_prediction"] is not None


class TestSessionAccuracyTracker:
    def test_returns_none_before_ten_frames(self):
        tracker = SessionAccuracyTracker()
        for _ in range(9):
            result = tracker.update("A", 0.9)
        assert result["stability_score"] is None
        assert result["recommendation"] is None
        assert result["frame_count"] == 9

    def test_perfectly_stable_predictions_score_1(self):
        tracker = SessionAccuracyTracker()
        for _ in range(20):
            result = tracker.update("A", 0.9)
        assert result["stability_score"] == 1.0
        assert result["dominant_letter"] == "A"
        assert result["recommendation"] is None

    def test_fully_unstable_predictions_score_0(self):
        tracker = SessionAccuracyTracker()
        letters = ["A", "B"]
        for i in range(20):
            result = tracker.update(letters[i % 2], 0.9)
        assert result["stability_score"] == 0.0
        assert result["recommendation"] == "Try better lighting or move your hand closer"

    def test_stability_score_is_not_inflated_before_the_window_fills(self):
        """
        Regression test: dividing changes by a hardcoded 29 (the full
        window size minus one) instead of the actual number of comparisons
        made so far would floor the worst-case score at ~0.52 for a
        10-frame window, even for maximally unstable input. It must reach
        a genuine 0.0 as soon as every available comparison is a change.
        """
        tracker = SessionAccuracyTracker()
        letters = ["A", "B"]
        for i in range(10):
            result = tracker.update(letters[i % 2], 0.9)
        assert result["stability_score"] == 0.0

    def test_moderate_instability_gives_the_intermediate_recommendation(self):
        tracker = SessionAccuracyTracker()
        # 1 change every 3 frames over a 30-frame window: changes=9 of 29
        # comparisons -> stability ~0.69, clearly in the 0.65-0.85 band that
        # should NOT trigger either recommendation... use a smaller ratio
        # instead to land deliberately in the 0.4-0.65 "unstable" band.
        sequence = (["A"] * 2 + ["B"] * 2) * 8
        for letter in sequence[:29]:
            result = tracker.update(letter, 0.9)
        assert 0.4 <= result["stability_score"] < 0.65
        assert result["recommendation"] == "Detection is unstable — hold each sign still"

    def test_rolling_window_caps_at_60_and_older_frames_drop_off(self):
        tracker = SessionAccuracyTracker()
        for _ in range(50):
            tracker.update("A", 0.9)
        for _ in range(20):
            result = tracker.update("B", 0.9)
        assert len(tracker.recent_predictions) == 60
        assert result["dominant_letter"] == "B"
