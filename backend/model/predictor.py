from __future__ import annotations

import logging
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .gesture_rules import GestureRules
from .inference import HandFlowInference

logger = logging.getLogger("handflow")

# Above this, a gesture is confident enough to override a spelling-mode
# letter guess outright (someone likely relaxed into a gesture shape while
# meaning to spell). Below GESTURE_OVERRIDE_CONFIDENCE but above this, it's
# only worth a "did you mean" hint, not an override.
GESTURE_OVERRIDE_CONFIDENCE = 0.85
GESTURE_HINT_CONFIDENCE = 0.70
# Existing, separately-tuned threshold for an actual gesture-mode word
# confirmation (GestureRules.AMBIGUOUS_THRESHOLD gates individual detectors
# at 0.72; this is the predictor's own gate for turning that into a
# confirmed word versus silence).
GESTURE_FIRE_CONFIDENCE = 0.75
# In Gesture Mode, a letter this confident (and with no competing gesture
# signal) is worth suggesting a mode switch for.
LETTER_IN_GESTURE_MODE_CONFIDENCE = 0.92
# Both models combined are expected to finish well under this; logged as a
# warning (not enforced) so a real regression shows up in logs instead of
# silently degrading frame rate.
INFERENCE_BUDGET_MS = 10.0


class SessionAccuracyTracker:
    """
    Tracks how stable predictions are for one WebSocket connection.

    There's no ground truth for a live frame (nobody hand-labels what the
    user actually signed), so this uses prediction *stability* as a proxy
    for "is the model doing well on this user's hands and lighting right
    now": a model that's confidently right tends to hold the same
    prediction steady across consecutive frames, while poor lighting,
    occlusion, or a hand mid-transition between shapes tends to make the
    prediction flicker between candidates frame to frame.

    One instance per WebSocket connection (see routers/translate.py) — this
    must never be shared across connections/users, since mixing two
    different people's frames into one rolling window would make the
    stability signal meaningless for both.
    """

    WINDOW_SIZE = 60
    STABILITY_LOOKBACK = 30
    DOMINANT_LOOKBACK = 30

    def __init__(self) -> None:
        self.recent_predictions: deque[str] = deque(maxlen=self.WINDOW_SIZE)
        self.frame_count = 0

    def update(self, prediction: str, confidence: float) -> dict[str, Any]:
        self.recent_predictions.append(prediction)
        self.frame_count += 1

        if len(self.recent_predictions) < 10:
            return {
                "stability_score": None,
                "dominant_letter": None,
                "frame_count": self.frame_count,
                "recommendation": None,
            }

        window = list(self.recent_predictions)[-self.STABILITY_LOOKBACK :]
        # Adjacent-pair comparisons within the window — bounded by
        # STABILITY_LOOKBACK - 1 (29 once the window is full), but scaled to
        # however many pairs actually exist yet so a still-filling window
        # (10-29 frames) doesn't get an artificially inflated score from
        # dividing by a comparison count that hasn't happened yet.
        comparisons = len(window) - 1
        changes = sum(1 for i in range(1, len(window)) if window[i] != window[i - 1])
        stability_score = 1.0 - (changes / comparisons)

        recommendation = None
        if stability_score < 0.4:
            recommendation = "Try better lighting or move your hand closer"
        elif stability_score < 0.65:
            recommendation = "Detection is unstable — hold each sign still"

        dominant_window = list(self.recent_predictions)[-self.DOMINANT_LOOKBACK :]
        dominant_letter = Counter(dominant_window).most_common(1)[0][0]

        return {
            "stability_score": round(stability_score, 2),
            "dominant_letter": dominant_letter,
            "frame_count": self.frame_count,
            "recommendation": recommendation,
        }


class HandFlowPredictor:
    """
    WebSocket-facing wrapper: runs an ensemble of HandFlowNet (the trained
    letter classifier) and GestureRules (geometric whole-word gesture
    heuristics) so each can cross-validate the other — they're looking at
    the same 63 landmark values regardless of which mode the frontend is
    currently in. Translates the combined result into the WS response shape
    the frontend expects.

    GestureRules always runs first: it's deterministic pure-Python/numpy
    geometry, an order of magnitude cheaper than a matmul through
    HandFlowNet. HandFlowNet is *skipped* when the gesture signal already
    conclusively determines the output regardless of what the letter
    classifier would have said (see _nn_would_be_redundant) — but it still
    runs whenever the letter signal is actually needed for arbitration: the
    spelling-mode "did you mean [WORD]?" warning band and the gesture-mode
    "competing signal" ambiguity check both require both signals
    simultaneously, so those cases are deliberately *not* short-circuited.
    """

    def __init__(self) -> None:
        self.model_dir = Path(__file__).resolve().parent
        self.gesture_rules = GestureRules()
        self.inference: Optional[HandFlowInference] = None
        self.load_error: Optional[str] = None

        try:
            self.inference = HandFlowInference(
                checkpoint_path=self.model_dir / "handflow_asl.pth",
                scaler_path=self.model_dir / "scaler.pkl",
                encoder_path=self.model_dir / "label_encoder.pkl",
                calibration_path=self.model_dir / "calibration.json",
            )
        except Exception as exc:
            self.load_error = str(exc)
            print(f"HandFlowPredictor failed to load: {exc}")

    @property
    def is_loaded(self) -> bool:
        return self.inference is not None

    def raw_landmarks(self, landmarks_json: list[dict[str, Any]]) -> np.ndarray:
        if len(landmarks_json) != 21:
            raise ValueError(f"Expected 21 hand landmarks, received {len(landmarks_json)}")

        array = np.array(
            [
                [
                    float(point.get("x", 0.0)),
                    float(point.get("y", 0.0)),
                    float(point.get("z", 0.0)),
                ]
                for point in landmarks_json
            ],
            dtype=np.float32,
        )

        # Real MediaPipe output is always finite. NaN/Infinity can only
        # reach here from a malformed or malicious payload (Python's json
        # module accepts NaN/Infinity/-Infinity as an extension), and would
        # otherwise propagate silently through normalization/scaling into a
        # degenerate (but non-crashing) prediction — reject explicitly
        # instead, so the failure is a clean, intentional ValueError rather
        # than emergent numpy NaN-propagation behavior.
        if not np.isfinite(array).all():
            raise ValueError("Landmark coordinates must be finite numbers")

        return array

    def raw_landmark_history(
        self,
        landmark_history: Optional[Sequence[list[dict[str, Any]] | np.ndarray]],
    ) -> list[np.ndarray]:
        """
        Accepts either raw JSON landmark frames (list[dict]) or already-
        converted flat (63,) float32 arrays. routers/translate.py caches
        each frame's array once, at receive time, instead of storing raw
        JSON and reconverting the *entire* rolling window from scratch on
        every tick -- the np.ndarray branch below is that fast path (a
        cheap reshape + finite check, no per-coordinate float() parsing),
        kept alongside the original JSON path so any other caller passing
        raw JSON (as every existing test does) is unaffected.
        """
        if not landmark_history:
            return []

        history: list[np.ndarray] = []
        for frame in landmark_history:
            try:
                if isinstance(frame, np.ndarray):
                    array = frame.reshape(-1)
                    if array.size != 63 or not np.isfinite(array).all():
                        return []
                    history.append(array.astype(np.float32, copy=False))
                else:
                    history.append(self.raw_landmarks(frame).reshape(-1))
            except Exception:
                # A malformed historical frame should not poison the current
                # frame. Motion signs simply won't fire without a clean
                # contiguous window.
                return []
        return history

    def _classify_gesture(
        self,
        flat_landmarks: np.ndarray,
        raw_history: Sequence[np.ndarray],
    ) -> Optional[dict[str, Any]]:
        if raw_history:
            return self.gesture_rules.classify(flat_landmarks, raw_history)
        return self.gesture_rules.classify(flat_landmarks)

    @staticmethod
    def _empty_ensemble() -> dict[str, Any]:
        return {
            "nn_prediction": None,
            "nn_confidence": None,
            "gesture_prediction": None,
            "gesture_confidence": None,
            "override_applied": False,
        }

    @staticmethod
    def _nn_would_be_redundant(gesture_confidence: Optional[float], normalized_mode: str) -> bool:
        """
        True only when GestureRules' result alone already determines the
        final output no matter what HandFlowNet would say. In Gesture Mode
        that's still just the fire threshold: a fired gesture wins
        regardless of the letter signal, by design (the user's intent in
        that mode is gesture signing, not spelling), so this must mirror
        _predict_gesture's own fire threshold exactly, not just "did some
        gesture match at all" (GestureRules' own, lower, AMBIGUOUS_THRESHOLD
        — the gesture-mode competing-signal check sits between that
        threshold and the fire one, and still needs the letter signal).

        In Spelling Mode, gesture confidence alone can no longer make the
        letter signal irrelevant: _predict_spelling weighs gesture_confidence
        against nn_confidence itself (see there), so nn_confidence is a
        required input to that decision, not a value we can skip computing
        and discard. This is slower (HandFlowNet now runs every spelling-mode
        frame, not just the ones GestureRules leaves ambiguous) but fixes a
        real accuracy bug: a fixed-confidence gesture heuristic (e.g. YES's
        closed-fist score, geometrically identical to the ASL letter S)
        could previously override a 95%+-confident, correct letter
        classification outright, just for clearing its own fixed floor.
        """
        if gesture_confidence is None:
            return False
        if normalized_mode == "spelling":
            return False
        return gesture_confidence > GESTURE_FIRE_CONFIDENCE

    def _combine(
        self,
        nn_result: Optional[dict[str, Any]],
        gesture_result: Optional[dict[str, Any]],
        normalized_mode: str,
    ) -> dict[str, Any]:
        """
        Shared by predict() and predict_many(): given one hand's raw
        HandFlowNet + GestureRules outputs, applies the mode-dependent
        override/warning arbitration. Factored out so the single-hand and
        batched paths can never drift apart on this logic.

        nn_result is None exactly when _nn_would_be_redundant said calling
        HandFlowNet wasn't worth it — the empty nn_prediction/nn_confidence
        below are never actually read by _predict_spelling/_predict_gesture
        in that case (the override/fire branch returns before touching
        them), they only end up in the ensemble diagnostic block, honestly
        reported as "not computed" rather than stale/fake values.
        """
        if nn_result is not None:
            nn_prediction = str(nn_result["prediction"])
            nn_confidence = float(nn_result["confidence"])
            nn_top3 = [{"label": entry["label"], "conf": entry["confidence"]} for entry in nn_result["top_3"]]
        else:
            # Placeholders only -- _predict_spelling/_predict_gesture never
            # actually read these when nn_result is None (the override/fire
            # branch returns first). The ensemble block below reports the
            # honest "not computed" None instead of these placeholders.
            nn_prediction = ""
            nn_confidence = 0.0
            nn_top3 = []

        gesture_prediction = str(gesture_result["word"]).upper() if gesture_result else None
        gesture_confidence = float(gesture_result["confidence"]) if gesture_result else None

        ensemble = {
            "nn_prediction": nn_prediction if nn_result is not None else None,
            "nn_confidence": nn_confidence if nn_result is not None else None,
            "gesture_prediction": gesture_prediction,
            "gesture_confidence": gesture_confidence,
            "override_applied": False,
        }

        if normalized_mode == "spelling":
            return self._predict_spelling(
                nn_prediction, nn_confidence, nn_top3, gesture_result, gesture_prediction, gesture_confidence, ensemble
            )

        return self._predict_gesture(
            nn_prediction, nn_confidence, nn_top3, gesture_result, gesture_prediction, gesture_confidence, ensemble
        )

    def predict(
        self,
        landmarks_json: list[dict[str, Any]],
        mode: str = "spelling",
        landmark_history: Optional[Sequence[list[dict[str, Any]]]] = None,
    ) -> dict[str, Any]:
        start = time.perf_counter()

        if not self.is_loaded:
            return {
                "prediction": "",
                "type": "none",
                "confidence": 0,
                "top3": [],
                "inference_ms": round((time.perf_counter() - start) * 1000, 2),
                "ensemble": self._empty_ensemble(),
            }

        normalized_mode = mode if mode in {"spelling", "gesture"} else "spelling"
        raw_landmarks = self.raw_landmarks(landmarks_json)
        flat = raw_landmarks.reshape(-1)
        raw_history = self.raw_landmark_history(landmark_history)

        # GestureRules first: deterministic pure-Python/numpy geometry,
        # near-free next to a matmul through HandFlowNet. Its result decides
        # whether the neural net is even worth calling this frame -- see
        # _nn_would_be_redundant.
        gesture_result = self._classify_gesture(flat, raw_history)
        gesture_confidence = float(gesture_result["confidence"]) if gesture_result else None

        if self._nn_would_be_redundant(gesture_confidence, normalized_mode):
            nn_result = None
        else:
            nn_result = self.inference.predict(raw_landmarks)

        result = self._combine(nn_result, gesture_result, normalized_mode)

        elapsed_ms = (time.perf_counter() - start) * 1000
        if elapsed_ms > INFERENCE_BUDGET_MS:
            logger.warning(
                "Ensemble prediction exceeded budget: %.2fms > %.1fms (mode=%s)",
                elapsed_ms,
                INFERENCE_BUDGET_MS,
                normalized_mode,
            )

        result["inference_ms"] = round(elapsed_ms, 2)
        return result

    def predict_many(
        self,
        hands: list[tuple[str, list[dict[str, Any]]]],
        mode: str = "spelling",
        landmark_histories: Optional[dict[str, Sequence[list[dict[str, Any]]]]] = None,
    ) -> dict[str, dict[str, Any]]:
        """
        Batched counterpart to predict() for when multiple hands are
        present in the same frame. GestureRules runs per-hand first (no
        benefit to batching pure-Python/numpy geometry); only the hands
        whose gesture result doesn't already conclusively determine the
        output (see _nn_would_be_redundant) are then stacked into a single
        tensor and run through HandFlowNet together (see
        HandFlowInference.predict_batch) — this can be a batch smaller than
        the full hand count, including zero.

        A hand with malformed landmarks is excluded from the batch and
        degrades to an empty result on its own, without affecting any other
        (valid) hand's prediction in the same call — mirrors predict()'s
        per-call error surface, just applied per-hand instead of per-call.

        hands: (handedness, landmarks_json) pairs, in any order.
        Returns: one result dict per input hand, keyed by handedness, each
        shaped exactly like predict()'s return value.
        """
        start = time.perf_counter()

        if not self.is_loaded:
            empty = {
                "prediction": "",
                "type": "none",
                "confidence": 0,
                "top3": [],
                "ensemble": self._empty_ensemble(),
            }
            elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
            return {handedness: {**empty, "inference_ms": elapsed_ms} for handedness, _ in hands}

        normalized_mode = mode if mode in {"spelling", "gesture"} else "spelling"

        valid_handedness: list[str] = []
        raw_batch: list[np.ndarray] = []
        results: dict[str, dict[str, Any]] = {}

        for handedness, landmarks_json in hands:
            try:
                raw_batch.append(self.raw_landmarks(landmarks_json))
                valid_handedness.append(handedness)
            except Exception:
                results[handedness] = {
                    "prediction": "",
                    "type": "none",
                    "confidence": 0,
                    "top3": [],
                    "ensemble": self._empty_ensemble(),
                }

        # GestureRules first, for every valid hand: deterministic pure-
        # Python/numpy geometry, near-free next to a matmul through
        # HandFlowNet. Its result decides which hands (if any) still need
        # the neural net this frame -- see _nn_would_be_redundant.
        gesture_results: dict[str, Optional[dict[str, Any]]] = {}
        for handedness, raw in zip(valid_handedness, raw_batch):
            raw_history = self.raw_landmark_history((landmark_histories or {}).get(handedness))
            gesture_results[handedness] = self._classify_gesture(raw.reshape(-1), raw_history)

        needs_nn = [
            handedness
            for handedness in valid_handedness
            if not self._nn_would_be_redundant(
                float(gesture_results[handedness]["confidence"]) if gesture_results[handedness] else None,
                normalized_mode,
            )
        ]

        nn_results_by_hand: dict[str, Optional[dict[str, Any]]] = {h: None for h in valid_handedness}
        if needs_nn:
            # Only the hands that still need it are batched -- e.g. with
            # two hands present and one already conclusively overridden by
            # its gesture, this is a batch of one, not two.
            raw_by_hand = dict(zip(valid_handedness, raw_batch))
            batch = [raw_by_hand[h] for h in needs_nn]
            nn_results = self.inference.predict_batch(batch)
            for handedness, nn_result in zip(needs_nn, nn_results):
                nn_results_by_hand[handedness] = nn_result

        for handedness in valid_handedness:
            results[handedness] = self._combine(
                nn_results_by_hand[handedness], gesture_results[handedness], normalized_mode
            )

        elapsed_ms = (time.perf_counter() - start) * 1000
        if elapsed_ms > INFERENCE_BUDGET_MS:
            logger.warning(
                "Batched ensemble prediction exceeded budget: %.2fms > %.1fms (mode=%s, hands=%d)",
                elapsed_ms,
                INFERENCE_BUDGET_MS,
                normalized_mode,
                len(hands),
            )

        # Divided evenly across hands rather than repeating the full batch
        # total on each one -- this keeps routers/translate.py's existing
        # sum-across-hands total_inference_ms exactly equal to the real
        # elapsed time, the same invariant it had before batching existed.
        per_hand_ms = round(elapsed_ms / len(hands), 2) if hands else 0.0
        for handedness in results:
            results[handedness]["inference_ms"] = per_hand_ms

        return results

    def _predict_spelling(
        self,
        nn_prediction: str,
        nn_confidence: float,
        nn_top3: list[dict[str, Any]],
        gesture_result: Optional[dict[str, Any]],
        gesture_prediction: Optional[str],
        gesture_confidence: Optional[float],
        ensemble: dict[str, Any],
    ) -> dict[str, Any]:
        # A gesture this confident, held while "spelling", most likely means
        # the hand relaxed into a recognizable word shape rather than a
        # letter — but GestureRules' confidences are fixed, hand-tuned
        # constants per detector (e.g. YES's ~0.80-1.0 closed-fist score),
        # not a calibrated probability, and several of them are
        # geometrically identical to a real letter (YES's handshape *is*
        # ASL S). Clearing GESTURE_OVERRIDE_CONFIDENCE is necessary but no
        # longer sufficient: the override must also actually beat
        # HandFlowNet's own confidence for this frame, or a fixed ~0.85-0.90
        # gesture score would keep overriding a 95%+-confident, correct
        # letter every single time regardless of how sure the letter
        # classifier was (see test_predictor.py::
        # test_very_confident_letter_beats_a_barely_qualifying_gesture_override).
        if (
            gesture_result is not None
            and gesture_confidence is not None
            and gesture_confidence > GESTURE_OVERRIDE_CONFIDENCE
            and gesture_confidence > nn_confidence
        ):
            ensemble["override_applied"] = True
            return {
                "prediction": gesture_prediction,
                "type": "word",
                "confidence": gesture_confidence,
                "top3": [{"label": gesture_prediction, "conf": gesture_confidence}],
                "synonyms": gesture_result.get("synonyms", []),
                "category": gesture_result.get("category", "gesture"),
                "ensemble": ensemble,
            }

        result: dict[str, Any] = {
            "prediction": nn_prediction,
            "type": "letter",
            "confidence": nn_confidence,
            "top3": nn_top3,
            "ensemble": ensemble,
        }

        # Not confident enough to override -- either below its own fixed
        # floor, or it cleared that floor but still lost to a more
        # confident letter classification above -- but too close to ignore.
        # Let the frontend offer a "did you mean [WORD]?" hint without
        # touching the actual letter prediction. Deliberately no upper
        # bound here (unlike the old GESTURE_HINT_CONFIDENCE <= x <=
        # GESTURE_OVERRIDE_CONFIDENCE band): the override branch above
        # already returns first whenever the gesture actually wins, so
        # anything that reaches this point and still clears the hint floor
        # is, by construction, a real near-miss worth surfacing regardless
        # of which reason it didn't override.
        if (
            gesture_result is not None
            and gesture_confidence is not None
            and gesture_confidence >= GESTURE_HINT_CONFIDENCE
        ):
            result["gesture_warning"] = gesture_prediction
            result["gesture_conf"] = gesture_confidence

        return result

    def _predict_gesture(
        self,
        nn_prediction: str,
        nn_confidence: float,
        nn_top3: list[dict[str, Any]],
        gesture_result: Optional[dict[str, Any]],
        gesture_prediction: Optional[str],
        gesture_confidence: Optional[float],
        ensemble: dict[str, Any],
    ) -> dict[str, Any]:
        gesture_fired = gesture_result is not None and gesture_confidence is not None and gesture_confidence > GESTURE_FIRE_CONFIDENCE

        if gesture_fired:
            return {
                "prediction": gesture_prediction,
                "type": "word",
                "confidence": gesture_confidence,
                "top3": [{"label": gesture_prediction, "conf": gesture_confidence}],
                "synonyms": (gesture_result or {}).get("synonyms", []),
                "category": (gesture_result or {}).get("category", "gesture"),
                "ensemble": ensemble,
            }

        # No gesture fired. A high-confidence letter with no competing
        # gesture signal (even a sub-threshold one) is worth surfacing as a
        # "you might mean to be spelling" suggestion, distinct from a normal
        # gesture-mode "nothing detected" frame.
        no_competing_gesture = gesture_confidence is None or gesture_confidence <= GESTURE_HINT_CONFIDENCE
        if nn_confidence > LETTER_IN_GESTURE_MODE_CONFIDENCE and no_competing_gesture:
            return {
                "prediction": nn_prediction,
                "type": "letter_in_gesture_mode",
                "confidence": nn_confidence,
                "top3": nn_top3,
                "ensemble": ensemble,
            }

        return {
            "prediction": "",
            "type": "none",
            "confidence": 0,
            "top3": [],
            "ensemble": ensemble,
        }


predictor = HandFlowPredictor()
