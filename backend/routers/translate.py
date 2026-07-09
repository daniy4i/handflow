import logging
import time
from collections import deque
from typing import Any, Optional

import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from model.gesture_rules import MOTION_WINDOW_FRAMES, STATIC_CONFIRMATION_FRAMES
from model.landmark_filter import LandmarkFilter
from model.predictor import SessionAccuracyTracker, predictor

router = APIRouter(tags=["translate"])
logger = logging.getLogger("handflow")

# Real browsers send ~24-30 frames/sec; this caps actual model inference
# well above that (60fps) so normal use is unaffected, while a non-browser
# client blasting frames as fast as possible can't force unbounded PyTorch
# inference calls on a single connection — a real compute-DoS vector, since
# unlike the HTTP AI endpoints this one has no slowapi rate limit
# (WebSocket connections don't fit that request-based model). This gates the
# whole frame (both hands, if two are present) as one unit, same as before
# two-hand support existed — two hands still comfortably fit the budget.
MIN_INFERENCE_INTERVAL_MS = 1000 / 60

VALID_HANDEDNESS = {"Left", "Right"}

# Once a hand is "active" (the one driving the single confirmed letter/word
# stream — see useWordBuilder.ts, which has no concept of two parallel
# streams), the other hand must be clearly more confident before taking
# over. Without this, two hands hovering at similar confidence would flap
# the output stream between them every other frame.
ACTIVE_HAND_SWITCH_MARGIN = 0.08

# Per-hand landmark history is shared by GestureRules' motion detectors
# (NO/PLEASE, MOTION_WINDOW_FRAMES lookback) and its static-gesture
# confirmation (numbers + the original 6 words, STATIC_CONFIRMATION_FRAMES
# lookback) -- sized to whichever needs more, since GestureRules.classify
# slices the tail each consumer actually wants from the same buffer.
LANDMARK_HISTORY_MAXLEN = max(MOTION_WINDOW_FRAMES, STATIC_CONFIRMATION_FRAMES)


def _empty_hand_prediction() -> dict[str, Any]:
    return {
        "prediction": "",
        "type": "none",
        "confidence": 0,
        "top3": [],
        "inference_ms": 0,
        "ensemble": None,
        "session_accuracy": None,
    }


def _extract_hands(frame: dict[str, Any]) -> list[tuple[str, Any]]:
    """
    Pulls (handedness, landmarks) pairs out of a frame's "hands" field,
    silently dropping any entry that isn't well-formed — one malformed or
    malicious hand must never take down processing of the other, valid
    hand in the same frame. Duplicate handedness labels keep only the
    first occurrence (a real MediaPipe frame never sends two hands with
    the same label; a malformed client might).
    """
    raw_hands = frame.get("hands", [])
    if not isinstance(raw_hands, list):
        return []

    seen: set[str] = set()
    result: list[tuple[str, Any]] = []
    for entry in raw_hands:
        if not isinstance(entry, dict):
            continue

        handedness = entry.get("handedness")
        landmarks = entry.get("landmarks")

        if handedness not in VALID_HANDEDNESS or handedness in seen:
            continue
        if not isinstance(landmarks, list):
            continue

        seen.add(handedness)
        result.append((handedness, landmarks))

    return result


def _pick_active_hand(
    hand_results: dict[str, dict[str, Any]],
    previous_active: Optional[str],
) -> Optional[str]:
    """
    Fingerspelling and the gesture set are both single-hand ASL conventions
    (see model/gesture_rules.py) — there is one confirmed-output stream, not
    two parallel ones, so exactly one hand must drive it at a time. Chosen
    by current-frame confidence, with hysteresis favoring whichever hand was
    already active so near-equal confidence doesn't flap the output between
    hands frame to frame.
    """
    candidates = {
        label: result["confidence"]
        for label, result in hand_results.items()
        if result["type"] != "none"
    }

    if not candidates:
        return None

    if len(candidates) == 1:
        return next(iter(candidates))

    if previous_active in candidates:
        other_best = max(
            (confidence for label, confidence in candidates.items() if label != previous_active),
            default=0.0,
        )
        if candidates[previous_active] >= other_best - ACTIVE_HAND_SWITCH_MARGIN:
            return previous_active

    return max(candidates, key=lambda label: candidates[label])


@router.websocket("/ws/translate")
async def translate_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    frame_id = 0
    last_inference_at_ms = 0.0
    # One tracker per hand per connection, created lazily as each handedness
    # label is actually seen — never shared across hands or connections,
    # since mixing frames from two different hands (or two different
    # people) into one rolling stability window would make the signal
    # meaningless for all of them. See SessionAccuracyTracker.
    accuracy_trackers: dict[str, SessionAccuracyTracker] = {}
    # One One-Euro-Filter per hand per connection, same lifecycle and
    # keying as accuracy_trackers -- smooths raw landmark jitter before
    # either HandFlowNet or GestureRules ever sees the coordinates. See
    # model/landmark_filter.py for the tunable MIN_CUTOFF_HZ/BETA constants.
    landmark_filters: dict[str, LandmarkFilter] = {}
    # Per-hand rolling history, shared by short-motion gesture rules
    # (NO/PLEASE) and static-gesture confirmation (numbers + the original 6
    # words) -- stores already-converted flat (63,) float32 arrays, not raw
    # JSON, so the window only ever pays a conversion cost for the one new
    # frame each tick instead of reconverting the whole buffer every time
    # (see the append below and HandFlowPredictor.raw_landmark_history).
    # Sized to the longer of the two consumers' lookback needs (GestureRules
    # itself takes whatever length it's given and slices the tail each
    # consumer actually wants -- see GestureRules.classify), and cleared as
    # soon as a hand disappears, so neither a partial motion nor a partial
    # static-confirmation streak can bridge an exit/re-entry.
    landmark_histories: dict[str, deque[np.ndarray]] = {}
    active_hand: Optional[str] = None
    connection_mode = websocket.query_params.get("mode")
    if connection_mode not in {"spelling", "gesture"}:
        connection_mode = None

    client = f"{websocket.client.host}:{websocket.client.port}" if websocket.client else "unknown"
    logger.info("WebSocket connected", extra={"client": client, "mode": connection_mode})

    try:
        while True:
            try:
                frame = await websocket.receive_json()
            except WebSocketDisconnect:
                raise
            except Exception as exc:
                # Malformed payload (invalid JSON, etc.) must never take the
                # whole connection down — log it, tell the client, and keep
                # waiting for the next frame.
                logger.warning(
                    "Malformed WebSocket payload", extra={"client": client, "error": str(exc)}
                )
                await websocket.send_json(
                    {"type": "error", "error": "Malformed payload: expected JSON."}
                )
                continue

            received_at_ms = time.time() * 1000

            if not isinstance(frame, dict):
                logger.warning("Non-object WebSocket payload", extra={"client": client})
                await websocket.send_json(
                    {
                        "type": "error",
                        "error": "Malformed payload: expected a JSON object with a 'hands' field.",
                    }
                )
                continue

            hands_in = _extract_hands(frame)
            mode = connection_mode or frame.get("mode", "spelling")
            if mode not in {"spelling", "gesture"}:
                mode = "spelling"
            frame_id += 1
            request_timestamp = frame.get("timestamp")
            ws_latency_ms = 0.0

            if isinstance(request_timestamp, (int, float)):
                ws_latency_ms = max(received_at_ms - float(request_timestamp), 0.0)

            # DEBUG, not INFO: this fires ~24-30x/second per connected
            # client for the life of a session — at INFO it would drown out
            # everything else in production logs.
            logger.debug(
                "Frame received",
                extra={"client": client, "frame_id": frame_id, "hand_count": len(hands_in)},
            )

            hand_results: dict[str, dict[str, Any]] = {}
            should_infer = (
                bool(hands_in) and received_at_ms - last_inference_at_ms >= MIN_INFERENCE_INTERVAL_MS
            )

            if should_infer:
                last_inference_at_ms = received_at_ms

                filtered_hands_in: list[tuple[str, Any]] = []
                for handedness, landmarks in hands_in:
                    try:
                        hand_filter = landmark_filters.setdefault(handedness, LandmarkFilter())
                        filtered_hands_in.append(
                            (handedness, hand_filter.filter_landmarks(landmarks, received_at_ms))
                        )
                    except Exception as exc:
                        # Malformed landmarks -- pass the raw (unfiltered)
                        # values through so predictor.predict_many's own
                        # per-hand validation can reject them with its usual
                        # clean degrade-to-empty behavior, instead of losing
                        # the hand here on a filter-internal error.
                        logger.warning(
                            "Landmark filtering failed for frame",
                            extra={"client": client, "frame_id": frame_id, "handedness": handedness, "error": str(exc)},
                        )
                        filtered_hands_in.append((handedness, landmarks))

                present_hands = {handedness for handedness, _ in filtered_hands_in}
                for missing_handedness in list(landmark_histories):
                    if missing_handedness not in present_hands:
                        landmark_histories.pop(missing_handedness, None)

                # Built from the RAW (pre-filter) landmarks, not
                # filtered_hands_in -- the One Euro Filter's smoothing is
                # meant to steady a *held* pose, but it measurably damps
                # genuine fast motion below detect_no_motion/detect_please_
                # motion's amplitude thresholds (verified: it silently
                # broke PLEASE and changed NO's output entirely in testing),
                # actively fighting the thing motion detectors exist to see.
                # Static detectors (numbers included) and HandFlowNet still
                # get the filtered current frame via filtered_hands_in.
                for handedness, landmarks in hands_in:
                    history = landmark_histories.setdefault(
                        handedness,
                        deque(maxlen=LANDMARK_HISTORY_MAXLEN),
                    )
                    try:
                        # Convert once, here, and cache the array -- instead
                        # of storing raw JSON and letting predict_many's
                        # history handling reconvert the *entire* rolling
                        # window from scratch on every single tick (that was
                        # the actual per-frame cost regression: an O(window)
                        # JSON->float reconversion every frame instead of the
                        # O(1) a sliding window only actually needs). See
                        # HandFlowPredictor.raw_landmark_history's np.ndarray
                        # fast path, which trusts this is already valid.
                        history.append(predictor.raw_landmarks(landmarks).reshape(-1))
                    except Exception:
                        # Malformed frame -- leave history as-is. This only
                        # affects whether the window gains a new sample;
                        # predict_many's own per-hand handling separately
                        # degrades *this frame's* classification if its
                        # landmarks are malformed.
                        pass

                landmark_history_snapshots = {
                    handedness: list(history)
                    for handedness, history in landmark_histories.items()
                }

                try:
                    # Every present hand's HandFlowNet forward pass is
                    # batched into a single call instead of one call per
                    # hand -- see HandFlowPredictor.predict_many and
                    # HandFlowInference.predict_batch. A single malformed
                    # hand is isolated *inside* predict_many (it degrades to
                    # an empty result on its own without affecting the other
                    # hand), so this try/except only guards against a total
                    # failure of the batched call itself.
                    hand_results = predictor.predict_many(
                        filtered_hands_in,
                        mode=mode,
                        landmark_histories=landmark_history_snapshots,
                    )
                except Exception as exc:
                    logger.warning(
                        "Batched prediction failed for frame",
                        extra={"client": client, "frame_id": frame_id, "error": str(exc)},
                    )
                    hand_results = {handedness: _empty_hand_prediction() for handedness, _ in hands_in}
            else:
                if not hands_in:
                    landmark_histories.clear()
                # Rate-capped or no hands this frame — still report which
                # hands the camera saw, just without running inference.
                for handedness, _ in hands_in:
                    hand_results[handedness] = _empty_hand_prediction()

            # Stability is only meaningful for an actual recognized letter or
            # word — an empty/no-hand frame isn't a "prediction" to track, it
            # would just inject false instability into that hand's rolling
            # window. Tracked independently per hand (see accuracy_trackers).
            for handedness, result in hand_results.items():
                if result["type"] != "none" and result["prediction"]:
                    tracker = accuracy_trackers.setdefault(handedness, SessionAccuracyTracker())
                    session_accuracy = tracker.update(result["prediction"], result["confidence"])
                    result["session_accuracy"] = session_accuracy if frame_id % 10 == 0 else None
                else:
                    result["session_accuracy"] = None

            active_hand = _pick_active_hand(hand_results, active_hand)
            total_inference_ms = round(
                sum(result.get("inference_ms", 0) for result in hand_results.values()), 2
            )

            response = {
                "hands": hand_results,
                "hand_count": len(hands_in),
                "active_hand": active_hand,
                "frame_id": frame_id,
                "total_frames": frame_id,
                "ws_latency_ms": round(ws_latency_ms, 2),
                "mode": mode,
                "inference_ms": total_inference_ms,
            }

            try:
                await websocket.send_json(response)
            except Exception:
                # Client almost certainly disconnected between the receive
                # and this send; let the outer WebSocketDisconnect handler
                # (or the loop simply ending) take care of cleanup.
                break
    except WebSocketDisconnect:
        logger.info(
            "WebSocket disconnected", extra={"client": client, "frames_processed": frame_id}
        )
