"""
Tests for the GestureRules stub (model/gesture_rules.py) — the strict
whole-word gesture classifier supporting GOOD, BAD, STOP, HELLO,
I LOVE YOU, YES, OKAY, ASL numbers 0-10, plus short-motion NO and PLEASE.

Fixtures below hand-construct MediaPipe-style flat landmark arrays (21
points x/y/z = 63 floats) that satisfy each detector's specific geometric
conditions, rather than relying on real webcam captures.
"""
from __future__ import annotations

import numpy as np
import pytest

from model.gesture_rules import (
    HAND_PIPELINE_FPS,
    MIN_MOTION_FRAMES,
    MOTION_WINDOW_FRAMES,
    MOTION_WINDOW_MS,
    STATIC_CONFIRMATION_FRAMES,
    GestureRules,
)

WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20


def _neutral_points() -> dict[int, tuple[float, float, float]]:
    """A loose, half-open hand that shouldn't satisfy any single detector."""
    return {
        WRIST: (0.50, 0.50, 0.0),
        THUMB_CMC: (0.34, 0.48, 0.0),
        THUMB_MCP: (0.32, 0.46, 0.0),
        THUMB_IP: (0.30, 0.45, 0.0),
        THUMB_TIP: (0.30, 0.45, 0.0),
        INDEX_MCP: (0.44, 0.45, 0.0),
        INDEX_PIP: (0.44, 0.45, 0.0),
        INDEX_DIP: (0.44, 0.45, 0.0),
        INDEX_TIP: (0.44, 0.45, 0.0),
        MIDDLE_MCP: (0.50, 0.45, 0.0),
        MIDDLE_PIP: (0.50, 0.45, 0.0),
        MIDDLE_DIP: (0.50, 0.45, 0.0),
        MIDDLE_TIP: (0.50, 0.45, 0.0),
        RING_MCP: (0.56, 0.45, 0.0),
        RING_PIP: (0.56, 0.45, 0.0),
        RING_DIP: (0.56, 0.45, 0.0),
        RING_TIP: (0.56, 0.45, 0.0),
        PINKY_MCP: (0.62, 0.45, 0.0),
        PINKY_PIP: (0.62, 0.45, 0.0),
        PINKY_DIP: (0.62, 0.45, 0.0),
        PINKY_TIP: (0.62, 0.45, 0.0),
    }


def build(overrides: dict[int, tuple[float, float, float]] | None = None) -> np.ndarray:
    points = _neutral_points()
    points.update(overrides or {})
    flat = np.zeros(63, dtype=np.float32)
    for index, (x, y, z) in points.items():
        flat[index * 3 : index * 3 + 3] = (x, y, z)
    return flat


def _extended(mcp_x: float, mcp_y: float = 0.45) -> tuple[float, float, float]:
    return (mcp_x, mcp_y - 0.25, 0.0)


def _curled(mcp_x: float, mcp_y: float = 0.45) -> tuple[float, float, float]:
    return (mcp_x, mcp_y + 0.08, 0.0)


GOOD_LANDMARKS = build(
    {
        WRIST: (0.50, 0.10, 0.0),
        THUMB_MCP: (0.40, 0.44, 0.0),
        THUMB_IP: (0.40, 0.38, 0.0),
        THUMB_TIP: (0.30, 0.30, 0.0),
        INDEX_TIP: _curled(0.44),
        MIDDLE_TIP: _curled(0.50),
        RING_TIP: _curled(0.56),
        PINKY_TIP: _curled(0.62),
    }
)

BAD_LANDMARKS = build(
    {
        WRIST: (0.50, 0.15, 0.0),
        THUMB_MCP: (0.40, 0.44, 0.0),
        THUMB_IP: (0.40, 0.50, 0.0),
        THUMB_TIP: (0.30, 0.60, 0.0),
        INDEX_TIP: _curled(0.44),
        MIDDLE_TIP: _curled(0.50),
        RING_TIP: _curled(0.56),
        PINKY_TIP: _curled(0.62),
    }
)

_OPEN_PALM_FINGERS = {
    INDEX_TIP: _extended(0.40),
    MIDDLE_TIP: _extended(0.50),
    RING_TIP: _extended(0.60),
    PINKY_TIP: _extended(0.70),
    THUMB_MCP: (0.30, 0.44, 0.0),
    THUMB_TIP: (0.15, 0.35, 0.0),
}

STOP_LANDMARKS = build({**_OPEN_PALM_FINGERS, WRIST: (0.50, 0.60, 0.0)})
HELLO_LANDMARKS = build({**_OPEN_PALM_FINGERS, WRIST: (0.50, 0.35, 0.0)})

ILY_LANDMARKS = build(
    {
        THUMB_MCP: (0.30, 0.44, 0.0),
        THUMB_TIP: (0.15, 0.35, 0.0),
        INDEX_TIP: _extended(0.40),
        MIDDLE_TIP: _curled(0.50),
        RING_TIP: _curled(0.56),
        PINKY_TIP: _extended(0.70),
    }
)

YES_LANDMARKS = build(
    {
        INDEX_TIP: (0.44, 0.55, 0.0),
        MIDDLE_TIP: (0.50, 0.55, 0.0),
        RING_TIP: (0.56, 0.55, 0.0),
        PINKY_TIP: (0.62, 0.55, 0.0),
        THUMB_IP: (0.32, 0.44, 0.0),
        THUMB_TIP: (0.30, 0.50, 0.0),
        WRIST: (0.50, 0.50, 0.0),
    }
)

OKAY_LANDMARKS = build(
    {
        THUMB_TIP: (0.44, 0.40, 0.0),
        INDEX_TIP: (0.44, 0.40, 0.0),
        MIDDLE_TIP: _extended(0.50),
        RING_TIP: _extended(0.58),
        PINKY_TIP: _extended(0.66),
    }
)

NUMBER_ZERO_LANDMARKS = build(
    {
        THUMB_TIP: (0.44, 0.46, 0.0),
        INDEX_TIP: (0.44, 0.46, 0.0),
        MIDDLE_TIP: _curled(0.50),
        RING_TIP: _curled(0.56),
        PINKY_TIP: _curled(0.62),
    }
)

NUMBER_ONE_LANDMARKS = build(
    {
        INDEX_TIP: _extended(0.44),
        MIDDLE_TIP: _curled(0.50),
        RING_TIP: _curled(0.56),
        PINKY_TIP: _curled(0.62),
        THUMB_MCP: (0.32, 0.46, 0.0),
        THUMB_TIP: (0.31, 0.49, 0.0),
    }
)

NUMBER_TWO_LANDMARKS = build(
    {
        INDEX_TIP: _extended(0.44),
        MIDDLE_TIP: _extended(0.50),
        RING_TIP: _curled(0.56),
        PINKY_TIP: _curled(0.62),
        THUMB_TIP: (0.30, 0.50, 0.0),
    }
)

NUMBER_THREE_LANDMARKS = build(
    {
        THUMB_MCP: (0.30, 0.44, 0.0),
        THUMB_TIP: (0.15, 0.35, 0.0),
        INDEX_TIP: _extended(0.44),
        MIDDLE_TIP: _extended(0.50),
        RING_TIP: _curled(0.56),
        PINKY_TIP: _curled(0.62),
    }
)

NUMBER_FOUR_LANDMARKS = build(
    {
        THUMB_MCP: (0.32, 0.46, 0.0),
        THUMB_TIP: (0.31, 0.49, 0.0),
        INDEX_TIP: _extended(0.40),
        MIDDLE_TIP: _extended(0.50),
        RING_TIP: _extended(0.60),
        PINKY_TIP: _extended(0.70),
    }
)

NUMBER_FIVE_LANDMARKS = build({**_OPEN_PALM_FINGERS, WRIST: (0.50, 0.78, 0.0)})

NUMBER_SIX_LANDMARKS = build(
    {
        INDEX_TIP: _extended(0.40),
        MIDDLE_TIP: _extended(0.50),
        RING_TIP: _extended(0.60),
        THUMB_TIP: (0.66, 0.43, 0.0),
        PINKY_TIP: (0.66, 0.43, 0.0),
    }
)

NUMBER_SEVEN_LANDMARKS = build(
    {
        INDEX_TIP: _extended(0.40),
        MIDDLE_TIP: _extended(0.50),
        RING_TIP: (0.60, 0.43, 0.0),
        PINKY_TIP: _extended(0.70),
        THUMB_TIP: (0.60, 0.43, 0.0),
    }
)

NUMBER_EIGHT_LANDMARKS = build(
    {
        INDEX_TIP: _extended(0.40),
        MIDDLE_TIP: (0.50, 0.43, 0.0),
        RING_TIP: _extended(0.60),
        PINKY_TIP: _extended(0.70),
        THUMB_TIP: (0.50, 0.43, 0.0),
    }
)

NUMBER_NINE_LANDMARKS = build(
    {
        WRIST: (0.50, 0.78, 0.0),
        THUMB_TIP: (0.44, 0.40, 0.0),
        INDEX_TIP: (0.44, 0.40, 0.0),
        MIDDLE_TIP: _extended(0.50),
        RING_TIP: _extended(0.58),
        PINKY_TIP: _extended(0.66),
    }
)

NUMBER_TEN_LANDMARKS = build(
    {
        WRIST: (0.50, 0.50, 0.0),
        THUMB_MCP: (0.40, 0.44, 0.0),
        THUMB_IP: (0.40, 0.39, 0.0),
        THUMB_TIP: (0.42, 0.30, 0.0),
        INDEX_TIP: (0.44, 0.55, 0.0),
        MIDDLE_TIP: (0.50, 0.55, 0.0),
        RING_TIP: (0.56, 0.55, 0.0),
        PINKY_TIP: (0.62, 0.55, 0.0),
    }
)

NO_LANDMARKS = build(
    {
        THUMB_TIP: (0.46, 0.43, 0.0),
        INDEX_TIP: (0.46, 0.43, 0.0),
        MIDDLE_TIP: (0.49, 0.43, 0.0),
        RING_TIP: _curled(0.56),
        PINKY_TIP: _curled(0.62),
    }
)

PLEASE_BASE_LANDMARKS = build(
    {
        WRIST: (0.50, 0.58, 0.0),
        THUMB_MCP: (0.36, 0.44, 0.0),
        THUMB_TIP: (0.25, 0.36, 0.0),
        INDEX_TIP: _extended(0.46),
        MIDDLE_TIP: _extended(0.50),
        RING_TIP: _extended(0.54),
        PINKY_TIP: _extended(0.58),
    }
)


def translate_landmarks(landmarks: np.ndarray, dx: float, dy: float, dz: float = 0.0) -> np.ndarray:
    translated = landmarks.copy()
    translated[0::3] += dx
    translated[1::3] += dy
    translated[2::3] += dz
    return translated


def make_no_motion_history() -> list[np.ndarray]:
    open_no = NUMBER_TWO_LANDMARKS.copy()
    almost_closed = NO_LANDMARKS.copy()
    almost_closed[THUMB_TIP * 3 : THUMB_TIP * 3 + 3] = (0.43, 0.43, 0.0)
    almost_closed[INDEX_TIP * 3 : INDEX_TIP * 3 + 3] = (0.50, 0.40, 0.0)
    almost_closed[MIDDLE_TIP * 3 : MIDDLE_TIP * 3 + 3] = (0.53, 0.40, 0.0)

    return [
        open_no,
        translate_landmarks(open_no, 0.002, 0.0),
        almost_closed,
        NO_LANDMARKS,
    ]


def make_please_motion_history() -> list[np.ndarray]:
    offsets = [
        (0.045, 0.0),
        (0.022, 0.040),
        (-0.022, 0.040),
        (-0.045, 0.0),
        (-0.022, -0.040),
        (0.022, -0.040),
        (0.045, 0.0),
    ]
    return [translate_landmarks(PLEASE_BASE_LANDMARKS, dx, dy) for dx, dy in offsets]


def hold(landmarks: np.ndarray, frames: int = STATIC_CONFIRMATION_FRAMES) -> list[np.ndarray]:
    """A genuinely held static pose: the same frame repeated, satisfying
    STATIC_CONFIRMATION_FRAMES trivially -- every static detector (numbers
    and the original 6 words alike) now requires this before classify()
    trusts a match, see STATIC_CONFIRMATION_FRAMES."""
    return [landmarks] * frames


def padded_motion_history(history: list[np.ndarray], total_length: int) -> list[np.ndarray]:
    """
    Prepends copies of `history`'s own first frame until the list reaches
    `total_length`. Used where a test needs enough *total* history to also
    satisfy static-gesture confirmation (STATIC_CONFIRMATION_FRAMES) while
    preserving a real motion fixture's exact tail (motion detectors only
    ever look at the last MOTION_WINDOW_FRAMES of whatever history they're
    given, so padding further back doesn't disturb them).
    """
    if len(history) >= total_length:
        return history
    return [history[0]] * (total_length - len(history)) + history


@pytest.fixture
def rules() -> GestureRules:
    return GestureRules()


@pytest.mark.parametrize(
    ("landmarks", "expected_word"),
    [
        (GOOD_LANDMARKS, "good"),
        (BAD_LANDMARKS, "bad"),
        (STOP_LANDMARKS, "stop"),
        (HELLO_LANDMARKS, "hello"),
        (ILY_LANDMARKS, "i love you"),
        (YES_LANDMARKS, "yes"),
        (OKAY_LANDMARKS, "okay"),
    ],
)
def test_classifies_each_supported_gesture(rules: GestureRules, landmarks, expected_word):
    """
    The original 6 words now require STATIC_CONFIRMATION_FRAMES of
    agreement too, same as numbers -- see STATIC_CONFIRMATION_FRAMES for
    why (they used to fire on a single matching frame, which is exactly
    what let a hand transiently forming e.g. YES's closed-fist shape during
    entry/exit fire it immediately). A genuinely held gesture satisfies
    that trivially via hold().
    """
    result = rules.classify(landmarks, landmark_history=hold(landmarks))

    assert result is not None
    assert result["word"] == expected_word
    assert result["type"] == "word"
    assert result["confidence"] > GestureRules.AMBIGUOUS_THRESHOLD


@pytest.mark.parametrize(
    ("landmarks", "expected_word"),
    [
        (GOOD_LANDMARKS, "good"),
        (BAD_LANDMARKS, "bad"),
        (STOP_LANDMARKS, "stop"),
        (HELLO_LANDMARKS, "hello"),
        (ILY_LANDMARKS, "i love you"),
        (YES_LANDMARKS, "yes"),
        (OKAY_LANDMARKS, "okay"),
    ],
)
def test_word_does_not_fire_on_a_single_frame_without_history(rules: GestureRules, landmarks, expected_word):
    """
    Companion to test_number_does_not_fire_on_a_single_frame_without_history:
    the same protection now applies to the original 6 words. Before this
    fix, this specific case (a single matching frame, no history) fired
    immediately for every one of these -- which is exactly what a hand
    transiently passing through e.g. YES's closed-fist shape during entry
    or exit did.
    """
    result = rules.classify(landmarks)

    assert result is None


@pytest.mark.parametrize(
    ("landmarks", "expected_word"),
    [
        (GOOD_LANDMARKS, "good"),
        (BAD_LANDMARKS, "bad"),
        (STOP_LANDMARKS, "stop"),
        (HELLO_LANDMARKS, "hello"),
        (ILY_LANDMARKS, "i love you"),
        (YES_LANDMARKS, "yes"),
        (OKAY_LANDMARKS, "okay"),
    ],
)
def test_word_does_not_fire_when_history_disagrees(rules: GestureRules, landmarks, expected_word):
    """Companion to test_number_does_not_fire_when_history_disagrees."""
    inconsistent_history = [build()] * (STATIC_CONFIRMATION_FRAMES - 1) + [landmarks]

    result = rules.classify(landmarks, landmark_history=inconsistent_history)

    assert result is None


NUMBER_CASES = [
    (NUMBER_ZERO_LANDMARKS, "0"),
    (NUMBER_ONE_LANDMARKS, "1"),
    (NUMBER_TWO_LANDMARKS, "2"),
    (NUMBER_THREE_LANDMARKS, "3"),
    (NUMBER_FOUR_LANDMARKS, "4"),
    (NUMBER_FIVE_LANDMARKS, "5"),
    (NUMBER_SIX_LANDMARKS, "6"),
    (NUMBER_SEVEN_LANDMARKS, "7"),
    (NUMBER_EIGHT_LANDMARKS, "8"),
    (NUMBER_NINE_LANDMARKS, "9"),
    (NUMBER_TEN_LANDMARKS, "10"),
]


@pytest.mark.parametrize(("landmarks", "expected_word"), NUMBER_CASES)
def test_classifies_each_number_when_held_consistently(rules: GestureRules, landmarks, expected_word):
    """
    Numbers require STATIC_CONFIRMATION_FRAMES of agreement (see
    GestureRules._confirmed_static) -- a genuinely held number sign
    satisfies that trivially, since every frame in its history is the same
    held pose.
    """
    result = rules.classify(landmarks, landmark_history=hold(landmarks))

    assert result is not None
    assert result["word"] == expected_word
    assert result["type"] == "word"
    assert result["confidence"] > GestureRules.AMBIGUOUS_THRESHOLD


@pytest.mark.parametrize(("landmarks", "expected_word"), NUMBER_CASES)
def test_number_does_not_fire_on_a_single_frame_without_history(rules: GestureRules, landmarks, expected_word):
    """
    This is the actual bug fix under test: numbers 0-10 overlap enough
    fingerspelled-letter handshapes (see
    test_letter_like_new_static_shapes_do_not_clear_spelling_override_threshold)
    that a single matching frame is not enough evidence -- a momentary,
    accidental collision (e.g. a letter mid-transition) must not fire a
    number the way it used to before STATIC_CONFIRMATION_FRAMES existed.
    """
    result = rules.classify(landmarks)

    assert result is None


@pytest.mark.parametrize(("landmarks", "expected_word"), NUMBER_CASES)
def test_number_does_not_fire_when_history_disagrees(rules: GestureRules, landmarks, expected_word):
    """
    The current frame matches a number, but the frames just before it in
    history matched nothing (or something else) -- exactly the "letter
    mid-transition happens to land on a number-shaped frame" case. Must not
    fire even though the *current* frame alone would satisfy the detector.
    """
    inconsistent_history = [build()] * (STATIC_CONFIRMATION_FRAMES - 1) + [landmarks]

    result = rules.classify(landmarks, landmark_history=inconsistent_history)

    assert result is None


@pytest.mark.parametrize(
    ("history", "expected_word"),
    [
        (make_no_motion_history(), "no"),
        (make_please_motion_history(), "please"),
    ],
)
def test_classifies_supported_short_motion_signs(rules: GestureRules, history, expected_word):
    result = rules.classify(history[-1], landmark_history=history)

    assert result is not None
    assert result["word"] == expected_word
    assert result["type"] == "word"
    assert result["confidence"] > GestureRules.AMBIGUOUS_THRESHOLD


def test_no_endpoint_alone_does_not_fire_without_tap_motion(rules: GestureRules):
    result = rules.classify(NO_LANDMARKS)

    assert result is None


@pytest.mark.parametrize(
    ("history", "expected_word"),
    [
        (make_no_motion_history(), "no"),
        (make_please_motion_history(), "please"),
    ],
)
def test_filtering_the_current_frame_does_not_break_motion_signs(
    rules: GestureRules, history, expected_word
):
    """
    Regression test for a real bug: routers/translate.py runs every
    incoming frame through a One Euro Filter (model/landmark_filter.py)
    before classification. That filter's smoothing is meant to steady a
    *held* pose, but running it over the motion history too measurably
    damped detect_no_motion/detect_please_motion's amplitude thresholds
    below their firing point -- PLEASE silently stopped firing entirely,
    and NO fired as the wrong word. The fix: landmark_histories in
    routers/translate.py is built from RAW (pre-filter) landmarks, not the
    filtered ones -- this test targets that same contract at the
    GestureRules level, independent of the router: classify() must still
    correctly detect motion signs when given a raw (unfiltered) history,
    which is what production actually passes it.
    """
    result = rules.classify(history[-1], landmark_history=history)

    assert result is not None
    assert result["word"] == expected_word


@pytest.mark.parametrize("history", [make_no_motion_history(), make_please_motion_history()])
def test_partial_motion_window_does_not_fire_when_hand_exits_mid_motion(
    rules: GestureRules,
    history,
):
    partial_history = history[: MIN_MOTION_FRAMES - 1]

    result = rules.classify(partial_history[-1], landmark_history=partial_history)

    assert result is None


def test_rejects_an_ambiguous_or_incomplete_handshape(rules: GestureRules):
    result = rules.classify(build())

    assert result is None


def test_rejects_when_multiple_gestures_score_simultaneously(rules: GestureRules, monkeypatch):
    monkeypatch.setattr(rules, "detect_good", lambda lms: ("good", 0.9))
    monkeypatch.setattr(rules, "detect_bad", lambda lms: ("bad", 0.9))

    # Both mocks ignore their input and always agree with themselves, so
    # this also trivially clears STATIC_CONFIRMATION_FRAMES -- held here
    # deliberately so the ambiguity guard is what's actually under test,
    # not just "not enough history yet".
    result = rules.classify(GOOD_LANDMARKS, landmark_history=hold(GOOD_LANDMARKS))

    assert result is None


def test_rejects_when_static_and_motion_gestures_score_simultaneously(
    rules: GestureRules,
    monkeypatch,
):
    monkeypatch.setattr(rules, "detect_good", lambda lms: ("good", 0.9))
    monkeypatch.setattr(rules, "detect_no_motion", lambda history: ("no", 0.9))

    # Padded to STATIC_CONFIRMATION_FRAMES total so detect_good's (mocked,
    # input-ignoring) match also clears static confirmation -- otherwise
    # this would trivially return None because GOOD never got enough
    # history, not because the ambiguity guard rejected two real
    # candidates. The real no-motion fixture's own tail is preserved so
    # detect_no_motion's motion-window slice is unaffected.
    history = padded_motion_history(make_no_motion_history(), STATIC_CONFIRMATION_FRAMES)
    result = rules.classify(history[-1], landmark_history=history)

    assert result is None


def test_motion_window_frame_count_matches_pipeline_rate():
    frame_interval_ms = 1000 / HAND_PIPELINE_FPS
    expected_frames = int(np.ceil(MOTION_WINDOW_MS / frame_interval_ms))

    assert MOTION_WINDOW_FRAMES == expected_frames == 7


@pytest.mark.parametrize(
    ("landmarks", "expected_word"),
    [
        (STOP_LANDMARKS, "stop"),
        (HELLO_LANDMARKS, "hello"),
        (GOOD_LANDMARKS, "good"),
        (OKAY_LANDMARKS, "okay"),
        (ILY_LANDMARKS, "i love you"),
        (YES_LANDMARKS, "yes"),
    ],
)
def test_original_gestures_keep_priority_over_new_static_shapes(
    rules: GestureRules, landmarks, expected_word
):
    result = rules.classify(landmarks, landmark_history=hold(landmarks))

    assert result is not None
    assert result["word"] == expected_word


@pytest.mark.parametrize(
    "landmarks",
    [
        NUMBER_ZERO_LANDMARKS,
        NUMBER_ONE_LANDMARKS,
        NUMBER_TWO_LANDMARKS,
        NUMBER_FOUR_LANDMARKS,
        NUMBER_FIVE_LANDMARKS,
        NUMBER_NINE_LANDMARKS,
        NUMBER_TEN_LANDMARKS,
    ],
)
def test_letter_like_new_static_shapes_do_not_clear_spelling_override_threshold(
    rules: GestureRules, landmarks
):
    """
    These shapes overlap common fingerspelled/flat-hand poses. They are usable
    in Gesture Mode, but must stay at or below predictor.py's spelling-mode
    override threshold (0.85) so A-Z fingerspelling keeps priority. Held
    consistently (see STATIC_CONFIRMATION_FRAMES) so the number actually
    fires and there's a confidence to check.
    """
    result = rules.classify(landmarks, landmark_history=hold(landmarks))

    assert result is not None
    assert result["confidence"] <= 0.85


def test_exposes_motion_scope_notes_for_supported_and_rejected_signs(rules: GestureRules):
    assert "no" in rules.MOTION_SIGN_NOTES
    assert "please" in rules.MOTION_SIGN_NOTES
    assert "thank you" in rules.DROPPED_MOTION_SIGNS
    assert "sorry" in rules.DROPPED_MOTION_SIGNS
    assert "more" in rules.DROPPED_MOTION_SIGNS
    assert "help" in rules.DROPPED_MOTION_SIGNS
    assert "want" in rules.DROPPED_MOTION_SIGNS
    assert "me/i" in rules.DROPPED_MOTION_SIGNS
    assert "you" in rules.DROPPED_MOTION_SIGNS
    assert "name" in rules.DROPPED_MOTION_SIGNS


def test_is_labeled_as_an_untrained_stub(rules: GestureRules):
    assert rules.is_trained is False


def test_raises_on_malformed_landmark_input(rules: GestureRules):
    with pytest.raises(ValueError):
        rules.classify(np.zeros(10, dtype=np.float32))


class TestHandEntryExitDoesNotFalselyFire:
    """
    Regression tests for a real, reported bug: a hand entering or leaving
    frame passes through a natural sequence of transient finger
    configurations (e.g. progressively uncurling: a closed fist -> 1 -> 2
    -> 3 -> 4 -> 5), and *every* static detector -- the original 6 words
    just as much as the 11 numbers -- was vulnerable to reading one of
    those transient shapes as a deliberate sign, producing exactly the
    "1, 2, 3, 4..." sequence users reported seeing while not intentionally
    signing anything. See STATIC_CONFIRMATION_FRAMES's docstring in
    model/gesture_rules.py for the full root-cause writeup.

    These run at a realistic (~300ms/shape), not adversarial, pace --
    confirmed empirically to be the natural per-waypoint dwell time a hand
    settles into during ordinary entry/exit motion.
    """

    BRISK_FRAMES_PER_WAYPOINT = 6  # ~300ms @ HAND_PIPELINE_FPS=20

    @staticmethod
    def _waypoints() -> list[np.ndarray]:
        numbers_by_word = {word: landmarks for landmarks, word in NUMBER_CASES}
        return [
            YES_LANDMARKS,  # a closed fist -- also exercises an original-6 word
            numbers_by_word["1"],
            numbers_by_word["2"],
            numbers_by_word["3"],
            numbers_by_word["4"],
            numbers_by_word["5"],
        ]

    def _entry_frames(self) -> list[np.ndarray]:
        frames: list[np.ndarray] = []
        for waypoint in self._waypoints():
            frames.extend([waypoint] * self.BRISK_FRAMES_PER_WAYPOINT)
        return frames

    @staticmethod
    def _run(rules: GestureRules, frames: list[np.ndarray]) -> list[tuple[int, str]]:
        history: list[np.ndarray] = []
        fires: list[tuple[int, str]] = []
        for i, lms in enumerate(frames):
            result = rules.classify(lms, landmark_history=list(history))
            history.append(lms)
            if result is not None:
                fires.append((i, result["word"]))
        return fires

    def test_brisk_hand_entry_does_not_fire_any_transient_shape(self, rules: GestureRules):
        fires = self._run(rules, self._entry_frames())
        assert fires == []

    def test_brisk_hand_exit_does_not_fire_any_transient_shape(self, rules: GestureRules):
        fires = self._run(rules, list(reversed(self._entry_frames())))
        assert fires == []

    def test_neutral_resting_hand_never_fires(self, rules: GestureRules):
        frames = [build(_neutral_points())] * 40
        fires = self._run(rules, frames)
        assert fires == []

    def test_rapid_in_and_out_does_not_fire(self, rules: GestureRules):
        """
        A shape appearing for a handful of frames, hand disappearing
        (history clears, mirroring routers/translate.py clearing
        landmark_histories for any handedness not present this frame),
        repeatedly -- never enough continuous presence to be a real,
        deliberate sign, even though the *same* shape recurs each time.
        """
        numbers_by_word = {word: landmarks for landmarks, word in NUMBER_CASES}
        shape = numbers_by_word["4"]
        fires: list[str] = []
        for _burst in range(6):
            history: list[np.ndarray] = []  # hand disappeared: history clears
            for _frame in range(5):
                result = rules.classify(shape, landmark_history=list(history))
                history.append(shape)
                if result is not None:
                    fires.append(result["word"])
        assert fires == []

    @pytest.mark.parametrize(("landmarks", "expected_word"), NUMBER_CASES)
    def test_real_held_number_still_fires_promptly_after_the_fix(
        self, rules: GestureRules, landmarks, expected_word
    ):
        """
        Acceptance criteria: the false-fire fix must not cost genuine
        signs their responsiveness. A real, deliberate hold clears
        STATIC_CONFIRMATION_FRAMES with room to spare.
        """
        fires = self._run(rules, hold(landmarks, STATIC_CONFIRMATION_FRAMES + 5))
        assert any(word == expected_word for _, word in fires)

    @pytest.mark.parametrize(
        ("landmarks", "expected_word"),
        [
            (GOOD_LANDMARKS, "good"),
            (BAD_LANDMARKS, "bad"),
            (STOP_LANDMARKS, "stop"),
            (HELLO_LANDMARKS, "hello"),
            (ILY_LANDMARKS, "i love you"),
            (YES_LANDMARKS, "yes"),
            (OKAY_LANDMARKS, "okay"),
        ],
    )
    def test_real_held_word_still_fires_promptly_after_the_fix(
        self, rules: GestureRules, landmarks, expected_word
    ):
        fires = self._run(rules, hold(landmarks, STATIC_CONFIRMATION_FRAMES + 5))
        assert any(word == expected_word for _, word in fires)
