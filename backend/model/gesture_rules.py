from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .gesture_recognizer import GesturePrediction

HAND_PIPELINE_FPS = 20
MOTION_WINDOW_MS = 350
MOTION_WINDOW_FRAMES = math.ceil(MOTION_WINDOW_MS / (1000 / HAND_PIPELINE_FPS))
MIN_MOTION_FRAMES = 4
# Root cause (confirmed with a synthetic hand-entry/exit simulation, see
# tests/test_gesture_rules.py's TestStaticConfirmationRejectsTransientShapes):
# a hand entering or leaving frame passes through a natural sequence of
# transient finger configurations (e.g. progressively uncurling: fist -> 1
# -> 2 -> 3 -> 4 -> 5), and *every* static (non-motion) detector -- the
# original 6 words just as much as the 11 numbers -- was vulnerable to
# reading one of those transient shapes as a deliberate sign:
#   - The original 6 words (GOOD/BAD/STOP/HELLO/I LOVE YOU/YES/OKAY) had NO
#     confirmation-across-frames requirement at all: classify() trusted a
#     single matching frame outright. YES in particular (a closed fist) is
#     exactly what a hand looks like at the start/end of an open<->fist
#     transition, and fired on frame one of a simulated entry, every time.
#   - Numbers had a *some* protection (this constant, formerly
#     NUMBER_CONFIRMATION_FRAMES=4) but the window was short enough that a
#     hand merely pausing at each transient shape for a few frames (a very
#     natural side effect of decelerating into/out of each position, not
#     unusually slow or contrived) satisfied it independently at every
#     step, producing exactly the "1, 2, 3, 4..." sequence reported.
# STATIC_CONFIRMATION_FRAMES now gates *every* static detector (numbers and
# the original 6 words alike) behind the same, longer requirement: the same
# word must be the *only* thing matching for this many consecutive recent
# frames. This is deliberately shorter than GESTURE_STABILIZER.minHoldMs
# (700ms, frontend/src/lib/recognitionConstants.ts) -- that hold gate still
# does most of the work for a *continuously* held sign; this window's job is
# narrower: make sure a transient, mid-transition shape's brief natural
# pause can't rack up enough consecutive backend-confirmed frames on its
# own to ever reach that frontend hold gate in the first place. See also
# the separate fix in useWordBuilder.ts, where the frontend's own hold
# streak wasn't being reset when a hand disappeared -- a second, independent
# bug that let brief, repeated (dis)appearances of a similar reading
# accumulate hold progress across the gaps.
STATIC_CONFIRMATION_MS = 500
STATIC_CONFIRMATION_FRAMES = math.ceil(STATIC_CONFIRMATION_MS / (1000 / HAND_PIPELINE_FPS))


class GestureRules:
    """
    TEMPORARY STUB — hand-written geometric heuristics, not a trained model.

    GestureRules recognizes a fixed set of static ASL word/sign gestures
    (GOOD, BAD, STOP, HELLO, I LOVE YOU, YES, OKAY, ASL numbers 0-10,
    plus a tiny set of short-motion signs) by checking finger extension/curl,
    thumb position, palm orientation, and a short rolling path of MediaPipe
    hand landmarks against hardcoded thresholds. There is no training data and
    no learned weights behind it — it is a rule-based placeholder standing in
    for a real classifier, satisfying the `GestureRecognizer` interface (see
    gesture_recognizer.py) so it can be swapped out later without touching the
    WebSocket handler or predictor.

    All supported gestures here are single-hand poses or short single-hand
    motions by convention (none require both hands simultaneously), so two-hand
    support (routers/translate.py) calls classify() once per detected hand
    independently with that hand's own history. A future two-handed gesture
    would need a different entry point that receives both hands' landmarks
    together.

    This classifier favors silence over wrong output. If multiple gestures score
    as plausible in the same frame, classify() returns None and the frontend
    keeps waiting for a cleaner hold.

    Replacing this with a trained classifier later:
      1. Collect labeled landmark sequences per gesture (similar to how
         model/train.py builds the fingerspelling dataset from
         data/landmarks.csv), one class per supported gesture word.
      2. Train a small classifier (e.g. a HandFlowNet-style MLP, or a
         sequence model if you want motion, not just a static pose) and
         save its weights under model/.
      3. Implement a new class — e.g. TrainedGestureClassifier — with a
         `classify(landmarks_63, landmark_history=None) ->
         Optional[GesturePrediction]` method and an `is_trained = True`
         attribute, matching this same interface.
      4. In predictor.py, swap `self.gesture_rules = GestureRules()` for the
         new class. Nothing else in the pipeline needs to change.
    """

    AMBIGUOUS_THRESHOLD = 0.72
    is_trained = False

    # These are explicit product notes, not classifier inputs. They keep the
    # static-rule scope honest for signs whose real ASL form depends on motion,
    # two hands, or body target context.
    STATIC_APPROXIMATION_NOTES = {
        "5": "ASL 5 overlaps a flat open palm; HANDFLOW only recognizes it as a low-frame number proxy so STOP/HELLO keep priority.",
        "9": "ASL 9 overlaps OKAY/F; HANDFLOW only recognizes it as a low-frame number proxy so OKAY keeps priority.",
        "10": "ASL 10 usually includes a small thumb shake; HANDFLOW recognizes only a compact vertical-thumb static proxy.",
    }
    MOTION_SIGN_NOTES = {
        "no": "NO requires a short index/middle-to-thumb tap motion over the last landmark window; the static endpoint alone is ignored.",
        "please": "PLEASE is recognized only as a flat-hand circular path; chest contact is not available from hand landmarks, so the rule stays conservative.",
    }
    DROPPED_MOTION_SIGNS = {
        "thank you": "Requires motion away from the chin; the still endpoint is just an open hand.",
        "sorry": "Requires circular fist motion on the chest; without body/chest location, the endpoint collides with YES/A/S.",
        "more": "Requires two O-hands tapping together; a single hand collides with O/0.",
        "help": "Requires an A-hand supported by the other palm plus movement; single hand collides with GOOD/10/A.",
        "want": "Requires two hands and pulling motion; a single claw pose is not enough.",
        "me/i": "Requires body target context; a still index point collides with ASL number 1/D-like shapes.",
        "you": "Requires pointing direction/target; a still index point collides with ASL number 1.",
        "name": "Requires two H/U hands tapping; a single static hand collides with fingerspelled letters.",
    }

    def __init__(self, vocabulary_path: Optional[str] = None) -> None:
        self.vocabulary_path = Path(vocabulary_path) if vocabulary_path else (
            Path(__file__).resolve().parents[1] / "data" / "asl_vocabulary.json"
        )
        self.vocabulary = self._load_vocabulary()

    def _load_vocabulary(self) -> dict[str, dict[str, Any]]:
        if not self.vocabulary_path.exists():
            return {}

        try:
            raw = json.loads(self.vocabulary_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

        return raw if isinstance(raw, dict) else {}

    @staticmethod
    def _as_flat_landmarks(landmarks_63: list[float] | np.ndarray) -> np.ndarray:
        landmarks = np.asarray(landmarks_63, dtype=np.float32).reshape(-1)
        if landmarks.size != 63:
            raise ValueError(f"Expected 63 landmark values, received {landmarks.size}")
        return landmarks

    def _as_landmark_frames(
        self,
        landmark_history: Optional[Sequence[list[float] | np.ndarray]],
    ) -> list[np.ndarray]:
        """
        Converts every historical frame to a flat (63,) array, WITHOUT
        truncating -- callers slice the tail length they actually need.
        Motion detectors (MOTION_WINDOW_FRAMES) and static-gesture
        confirmation (STATIC_CONFIRMATION_FRAMES) want different amounts of
        lookback; sharing this conversion means translate.py only has to
        maintain one per-hand history, sized to the longer of the two.
        """
        if not landmark_history:
            return []

        return [self._as_flat_landmarks(frame) for frame in landmark_history]

    @staticmethod
    def _bool_score(parts: list[tuple[float, bool]]) -> float:
        return round(sum(weight * float(condition) for weight, condition in parts), 4)

    @staticmethod
    def _distance(lms: np.ndarray, a: int, b: int) -> float:
        ax, ay, az = lms[a * 3 : a * 3 + 3]
        bx, by, bz = lms[b * 3 : b * 3 + 3]
        return float(((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2) ** 0.5)

    def _touching(self, lms: np.ndarray, a: int, b: int, threshold: float = 0.055) -> bool:
        return self._distance(lms, a, b) < threshold

    @staticmethod
    def _palm_center(lms: np.ndarray) -> np.ndarray:
        points = np.array(
            [
                lms[0:3],
                lms[5 * 3 : 5 * 3 + 3],
                lms[9 * 3 : 9 * 3 + 3],
                lms[13 * 3 : 13 * 3 + 3],
                lms[17 * 3 : 17 * 3 + 3],
            ],
            dtype=np.float32,
        )
        return points.mean(axis=0)

    def _motion_centers(self, history: Sequence[np.ndarray]) -> np.ndarray:
        return np.array([self._palm_center(frame) for frame in history], dtype=np.float32)

    @staticmethod
    def _path_length(points: np.ndarray) -> float:
        if len(points) < 2:
            return 0.0
        deltas = np.diff(points[:, :2], axis=0)
        return float(np.linalg.norm(deltas, axis=1).sum())

    def _flat_hand_for_motion(self, lms: np.ndarray) -> bool:
        fingers_extended = self.all_fingers_extended(lms)
        thumb_out = self.thumb_extended(lms)
        fingers_not_spread_wide = abs(self._x(lms, 8) - self._x(lms, 20)) < 0.18
        return fingers_extended and thumb_out and fingers_not_spread_wide

    def _path_is_circular(self, history: Sequence[np.ndarray]) -> bool:
        if len(history) < 6:
            return False

        centers = self._motion_centers(history)
        xy = centers[:, :2]
        path_length = self._path_length(centers)
        net_displacement = float(np.linalg.norm(xy[-1] - xy[0]))
        span_x = float(np.max(xy[:, 0]) - np.min(xy[:, 0]))
        span_y = float(np.max(xy[:, 1]) - np.min(xy[:, 1]))
        centered = xy - xy.mean(axis=0)
        signed_area = 0.5 * abs(
            float(
                np.dot(centered[:, 0], np.roll(centered[:, 1], -1))
                - np.dot(centered[:, 1], np.roll(centered[:, 0], -1))
            )
        )

        return (
            path_length >= 0.13
            and net_displacement <= 0.08
            and span_x >= 0.035
            and span_y >= 0.035
            and signed_area >= 0.0012
        )

    @staticmethod
    def _x(lms: np.ndarray, index: int) -> float:
        return float(lms[index * 3])

    @staticmethod
    def _y(lms: np.ndarray, index: int) -> float:
        return float(lms[index * 3 + 1])

    @staticmethod
    def _z(lms: np.ndarray, index: int) -> float:
        return float(lms[index * 3 + 2])

    def hand_height(self, lms: np.ndarray) -> str:
        y = self._y(lms, 0)
        if y < 0.3:
            return "forehead"
        if y < 0.5:
            return "face"
        if y < 0.7:
            return "chest"
        return "waist"

    def finger_extended(self, lms: np.ndarray, tip: int, mcp: int) -> bool:
        return self._y(lms, tip) < self._y(lms, mcp) - 0.055

    def finger_curled(self, lms: np.ndarray, tip: int, mcp: int) -> bool:
        return not self.finger_extended(lms, tip, mcp)

    def thumb_extended(self, lms: np.ndarray) -> bool:
        return abs(self._x(lms, 4) - self._x(lms, 2)) > 0.09

    def thumb_folded(self, lms: np.ndarray) -> bool:
        return not self.thumb_extended(lms)

    def all_fingers_extended(self, lms: np.ndarray) -> bool:
        return all(
            [
                self.finger_extended(lms, 8, 5),
                self.finger_extended(lms, 12, 9),
                self.finger_extended(lms, 16, 13),
                self.finger_extended(lms, 20, 17),
            ]
        )

    def all_fingers_curled(self, lms: np.ndarray) -> bool:
        return all(
            [
                self.finger_curled(lms, 8, 5),
                self.finger_curled(lms, 12, 9),
                self.finger_curled(lms, 16, 13),
                self.finger_curled(lms, 20, 17),
            ]
        )

    def palm_faces_up(self, lms: np.ndarray) -> bool:
        return self._z(lms, 9) > self._z(lms, 0)

    def palm_faces_body(self, lms: np.ndarray) -> bool:
        return self._z(lms, 9) < self._z(lms, 0) - 0.04

    def palm_faces_camera(self, lms: np.ndarray) -> bool:
        return self._z(lms, 9) >= self._z(lms, 0) - 0.04

    def detect_open_palm(self, lms: np.ndarray) -> tuple[str, float] | None:
        all_fingers = self.all_fingers_extended(lms)
        thumb_out = self.thumb_extended(lms)
        spread = abs(self._x(lms, 8) - self._x(lms, 20)) > 0.18
        middle_not_dropped = not (
            self._y(lms, 12) > self._y(lms, 8) + 0.04
            and self._y(lms, 12) > self._y(lms, 16) + 0.04
        )
        if not (all_fingers and thumb_out and spread and middle_not_dropped):
            return None

        height = self.hand_height(lms)
        if height in {"forehead", "face"}:
            return ("hello", 0.85)
        if height == "waist":
            # Low open-palm frames are reserved for the static ASL number 5
            # proxy. This prevents STOP and 5 from both firing.
            return None
        return ("stop", 0.85)

    def detect_i_love_you(self, lms: np.ndarray) -> tuple[str, float] | None:
        thumb = self.thumb_extended(lms)
        index = self.finger_extended(lms, 8, 5)
        middle = self.finger_curled(lms, 12, 9)
        ring = self.finger_curled(lms, 16, 13)
        pinky = self.finger_extended(lms, 20, 17)
        if not (thumb and index and middle and ring and pinky):
            return None
        return ("i love you", 0.90)

    def detect_good(self, lms: np.ndarray) -> tuple[str, float] | None:
        thumb_high = self._y(lms, 4) < self._y(lms, 3) - 0.025
        fingers_curled = self.all_fingers_curled(lms)
        if not (thumb_high and fingers_curled and self.thumb_extended(lms)):
            return None
        return ("good", 0.88)

    def detect_bad(self, lms: np.ndarray) -> tuple[str, float] | None:
        thumb_low = self._y(lms, 4) > self._y(lms, 2) + 0.025
        fingers_curled = self.all_fingers_curled(lms)
        if not (thumb_low and fingers_curled and self.thumb_extended(lms)):
            return None
        return ("bad", 0.88)

    def detect_fist(self, lms: np.ndarray) -> tuple[str, float] | None:
        """
        YES = ASL S-handshape: full closed fist, all fingertips tucked into
        palm, thumb resting across fingers. This intentionally avoids thumbs-up,
        ILY, open palm, and loose transitional hand shapes.
        """
        index_curled = self._y(lms, 8) > self._y(lms, 5) + 0.03
        middle_curled = self._y(lms, 12) > self._y(lms, 9) + 0.03
        ring_curled = self._y(lms, 16) > self._y(lms, 13) + 0.03
        pinky_curled = self._y(lms, 20) > self._y(lms, 17) + 0.03

        if not (index_curled and middle_curled and ring_curled and pinky_curled):
            return None

        thumb_tip_y = self._y(lms, 4)
        thumb_ip_y = self._y(lms, 3)
        thumb_not_pointing_up = thumb_tip_y > thumb_ip_y - 0.05
        if not thumb_not_pointing_up:
            return None

        thumb_tip_x = self._x(lms, 4)
        index_mcp_x = self._x(lms, 5)
        thumb_close_to_index = abs(thumb_tip_x - index_mcp_x) < 0.12

        wrist_y = self._y(lms, 0)
        middle_tip_y = self._y(lms, 12)
        hand_height = abs(middle_tip_y - wrist_y)
        hand_is_compact = hand_height < 0.25

        score = self._bool_score(
            [
                (0.35, index_curled),
                (0.25, middle_curled),
                (0.15, ring_curled),
                (0.10, pinky_curled),
                (0.10, thumb_not_pointing_up),
                (0.05, thumb_close_to_index),
            ]
        )

        if (
            index_curled
            and middle_curled
            and ring_curled
            and pinky_curled
            and thumb_not_pointing_up
            and hand_is_compact
            and score > 0.80
        ):
            return ("yes", score)
        return None

    def detect_ok_sign(self, lms: np.ndarray) -> tuple[str, float] | None:
        # Low-frame thumb/index-circle is reserved for the static ASL number 9
        # proxy. OKAY keeps priority at normal chest/face signing height.
        if self.hand_height(lms) == "waist":
            return None
        thumb_index_touch = self._distance(lms, 4, 8) < 0.045
        middle_up = self.finger_extended(lms, 12, 9)
        ring_up = self.finger_extended(lms, 16, 13)
        pinky_up = self.finger_extended(lms, 20, 17)
        if not (thumb_index_touch and middle_up and ring_up and pinky_up):
            return None
        return ("okay", 0.86)

    def detect_number_zero(self, lms: np.ndarray) -> tuple[str, float] | None:
        thumb_index_touch = self._touching(lms, 4, 8, 0.05)
        thumb_not_middle = not self._touching(lms, 4, 12, 0.075)
        other_fingers_curled = all(
            [
                self.finger_curled(lms, 12, 9),
                self.finger_curled(lms, 16, 13),
                self.finger_curled(lms, 20, 17),
            ]
        )
        if not (thumb_index_touch and thumb_not_middle and other_fingers_curled):
            return None
        return ("0", 0.80)

    def detect_number_one(self, lms: np.ndarray) -> tuple[str, float] | None:
        index_up = self.finger_extended(lms, 8, 5)
        middle_down = self.finger_curled(lms, 12, 9)
        ring_down = self.finger_curled(lms, 16, 13)
        pinky_down = self.finger_curled(lms, 20, 17)
        thumb_down = self.thumb_folded(lms)
        if not (index_up and middle_down and ring_down and pinky_down and thumb_down):
            return None
        return ("1", 0.80)

    def detect_number_two(self, lms: np.ndarray) -> tuple[str, float] | None:
        index_up = self.finger_extended(lms, 8, 5)
        middle_up = self.finger_extended(lms, 12, 9)
        ring_down = self.finger_curled(lms, 16, 13)
        pinky_down = self.finger_curled(lms, 20, 17)
        thumb_down = self.thumb_folded(lms)
        thumb_away = not self._touching(lms, 4, 8, 0.08) and not self._touching(lms, 4, 12, 0.08)
        if not (index_up and middle_up and ring_down and pinky_down and thumb_down and thumb_away):
            return None
        return ("2", 0.80)

    def detect_number_three(self, lms: np.ndarray) -> tuple[str, float] | None:
        thumb_out = self.thumb_extended(lms)
        index_up = self.finger_extended(lms, 8, 5)
        middle_up = self.finger_extended(lms, 12, 9)
        ring_down = self.finger_curled(lms, 16, 13)
        pinky_down = self.finger_curled(lms, 20, 17)
        if not (thumb_out and index_up and middle_up and ring_down and pinky_down):
            return None
        return ("3", 0.82)

    def detect_number_four(self, lms: np.ndarray) -> tuple[str, float] | None:
        four_up = all(
            [
                self.finger_extended(lms, 8, 5),
                self.finger_extended(lms, 12, 9),
                self.finger_extended(lms, 16, 13),
                self.finger_extended(lms, 20, 17),
            ]
        )
        thumb_down = self.thumb_folded(lms)
        fingers_spread = abs(self._x(lms, 8) - self._x(lms, 20)) > 0.14
        if not (four_up and thumb_down and fingers_spread):
            return None
        return ("4", 0.82)

    def detect_number_five(self, lms: np.ndarray) -> tuple[str, float] | None:
        all_fingers = self.all_fingers_extended(lms)
        thumb_out = self.thumb_extended(lms)
        spread = abs(self._x(lms, 8) - self._x(lms, 20)) > 0.18
        if not (all_fingers and thumb_out and spread and self.hand_height(lms) == "waist"):
            return None
        return ("5", 0.80)

    def detect_number_six(self, lms: np.ndarray) -> tuple[str, float] | None:
        thumb_pinky_touch = self._touching(lms, 4, 20, 0.06)
        index_up = self.finger_extended(lms, 8, 5)
        middle_up = self.finger_extended(lms, 12, 9)
        ring_up = self.finger_extended(lms, 16, 13)
        if not (thumb_pinky_touch and index_up and middle_up and ring_up):
            return None
        return ("6", 0.80)

    def detect_number_seven(self, lms: np.ndarray) -> tuple[str, float] | None:
        thumb_ring_touch = self._touching(lms, 4, 16, 0.06)
        index_up = self.finger_extended(lms, 8, 5)
        middle_up = self.finger_extended(lms, 12, 9)
        pinky_up = self.finger_extended(lms, 20, 17)
        if not (thumb_ring_touch and index_up and middle_up and pinky_up):
            return None
        return ("7", 0.80)

    def detect_number_eight(self, lms: np.ndarray) -> tuple[str, float] | None:
        thumb_middle_touch = self._touching(lms, 4, 12, 0.06)
        index_up = self.finger_extended(lms, 8, 5)
        ring_up = self.finger_extended(lms, 16, 13)
        pinky_up = self.finger_extended(lms, 20, 17)
        if not (thumb_middle_touch and index_up and ring_up and pinky_up):
            return None
        return ("8", 0.80)

    def detect_number_nine(self, lms: np.ndarray) -> tuple[str, float] | None:
        thumb_index_touch = self._touching(lms, 4, 8, 0.045)
        middle_up = self.finger_extended(lms, 12, 9)
        ring_up = self.finger_extended(lms, 16, 13)
        pinky_up = self.finger_extended(lms, 20, 17)
        if not (thumb_index_touch and middle_up and ring_up and pinky_up and self.hand_height(lms) == "waist"):
            return None
        return ("9", 0.80)

    def detect_number_ten(self, lms: np.ndarray) -> tuple[str, float] | None:
        thumb_vertical = self._y(lms, 4) < self._y(lms, 3) - 0.06
        thumb_compact = abs(self._x(lms, 4) - self._x(lms, 2)) < 0.07
        if not (thumb_vertical and thumb_compact and self.all_fingers_curled(lms)):
            return None
        return ("10", 0.80)

    def _is_no_endpoint(self, lms: np.ndarray) -> bool:
        """
        Endpoint for NO: index + middle gathered to the thumb, with
        ring/pinky curled. This is deliberately not a detector by itself:
        the actual sign needs the tap motion, so classify() only uses this
        as the final-state check for detect_no_motion().
        """
        thumb_to_index = self._touching(lms, 4, 8, 0.075)
        thumb_to_middle = self._touching(lms, 4, 12, 0.075)
        index_middle_close = self._touching(lms, 8, 12, 0.06)
        ring_down = self.finger_curled(lms, 16, 13)
        pinky_down = self.finger_curled(lms, 20, 17)
        return thumb_to_index and thumb_to_middle and index_middle_close and ring_down and pinky_down

    def detect_no_motion(self, history: Sequence[np.ndarray]) -> tuple[str, float] | None:
        if len(history) < MIN_MOTION_FRAMES:
            return None

        latest = history[-1]
        if not self._is_no_endpoint(latest):
            return None

        contact_distances = np.array(
            [
                (self._distance(frame, 4, 8) + self._distance(frame, 4, 12)) / 2
                for frame in history
            ],
            dtype=np.float32,
        )
        opened = float(np.max(contact_distances)) > 0.115
        closed = float(np.min(contact_distances[-2:])) < 0.072
        traveled = float(np.max(contact_distances) - np.min(contact_distances)) > 0.045

        if not (opened and closed and traveled):
            return None

        return ("no", 0.87)

    def detect_please_motion(self, history: Sequence[np.ndarray]) -> tuple[str, float] | None:
        if len(history) < 6:
            return None

        flat_frames = sum(1 for frame in history if self._flat_hand_for_motion(frame))
        if flat_frames / len(history) < 0.72:
            return None

        if not self._path_is_circular(history):
            return None

        return ("please", 0.86)

    def _entry(self, word: str) -> tuple[list[str], str]:
        if word.isdigit():
            return ([f"number {word}"], "number")
        if word == "no":
            return (["not", "none"], "negation")
        if word == "please":
            return (["kindly"], "social")

        entry = self.vocabulary.get(word, {})
        synonyms = entry.get("synonyms")
        category = entry.get("category")
        return (
            synonyms if isinstance(synonyms, list) else [],
            category if isinstance(category, str) else "gesture",
        )

    def _confirmed_static(
        self,
        detector: Callable[[np.ndarray], tuple[str, float] | None],
        lms: np.ndarray,
        static_confirmation_history: Sequence[np.ndarray],
    ) -> tuple[str, float] | None:
        """
        Requires `detector` to agree on the SAME word across the last
        STATIC_CONFIRMATION_FRAMES frames (including this one), not just
        the current frame -- see STATIC_CONFIRMATION_FRAMES for why this
        applies to every static detector now, numbers and the original 6
        words alike. With no history yet (a hand that just entered frame),
        nothing fires until enough frames accumulate, same tradeoff already
        accepted for NO/PLEASE.
        """
        current = detector(lms)
        if current is None or len(static_confirmation_history) < STATIC_CONFIRMATION_FRAMES:
            return None

        for frame in static_confirmation_history[-STATIC_CONFIRMATION_FRAMES:]:
            result = detector(frame)
            if result is None or result[0] != current[0]:
                return None

        return current

    def classify(
        self,
        landmarks_63: list[float] | np.ndarray,
        landmark_history: Optional[Sequence[list[float] | np.ndarray]] = None,
    ) -> Optional[GesturePrediction]:
        lms = self._as_flat_landmarks(landmarks_63)
        all_frames = self._as_landmark_frames(landmark_history)
        # Motion detectors (NO/PLEASE) keep their existing, separately-tuned
        # 350ms lookback exactly as before. Static-gesture confirmation
        # (below) uses a longer tail of the same underlying history instead
        # of a second, independently-maintained buffer.
        motion_history = all_frames[-MOTION_WINDOW_FRAMES:]
        static_confirmation_history = all_frames[-STATIC_CONFIRMATION_FRAMES:]

        static_detectors = [
            self.detect_i_love_you,
            self.detect_good,
            self.detect_bad,
            self.detect_open_palm,
            self.detect_fist,
            self.detect_ok_sign,
        ]
        number_detectors = [
            self.detect_number_zero,
            self.detect_number_one,
            self.detect_number_two,
            self.detect_number_three,
            self.detect_number_four,
            self.detect_number_five,
            self.detect_number_six,
            self.detect_number_seven,
            self.detect_number_eight,
            self.detect_number_nine,
            self.detect_number_ten,
        ]
        motion_detectors = [
            self.detect_no_motion,
            self.detect_please_motion,
        ]
        results = [
            result
            for detector in static_detectors
            if (result := self._confirmed_static(detector, lms, static_confirmation_history))
        ]
        results.extend(
            result
            for detector in number_detectors
            if (result := self._confirmed_static(detector, lms, static_confirmation_history))
        )
        if motion_history:
            results.extend(result for detector in motion_detectors if (result := detector(motion_history)))
        scores = [(word, score) for word, score in results if score > self.AMBIGUOUS_THRESHOLD]

        if len(scores) == 0:
            return None

        if len(scores) > 1:
            return None

        word, confidence = scores[0]
        synonyms, category = self._entry(word)
        return {
            "word": word,
            "confidence": round(float(confidence), 4),
            "type": "word",
            "synonyms": synonyms,
            "category": category,
        }

    def classify_word_gesture(self, landmarks_63: list[float] | np.ndarray) -> Optional[str]:
        result = self.classify(landmarks_63)
        return str(result["word"]).upper() if result else None
