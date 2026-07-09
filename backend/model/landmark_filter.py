"""
One Euro Filter for hand landmarks — smooths raw MediaPipe coordinates
before they reach HandFlowNet and GestureRules (see routers/translate.py,
where one LandmarkFilter is kept per hand per connection).

Reference: Casiez, Roussel, Vogel (2012), "1€ Filter: A Simple Speed-based
Low-pass Filter for Noisy Input in Interactive Systems." The filter adapts
its own cutoff frequency to how fast the signal is currently moving: near-
stationary (a held sign) gets heavy smoothing to kill sensor jitter, while
a fast, intentional movement (transitioning between signs) gets little to
no smoothing so it isn't perceived as lag.
"""
from __future__ import annotations

import math
from typing import Any, Optional

# Tunable — not magic numbers buried in the filter math below. Lower
# MIN_CUTOFF_HZ = smoother but more lag on slow/held gestures. Higher BETA =
# snappier response to fast intentional movement, at the cost of letting
# more jitter through while the hand is moving. DERIVATIVE_CUTOFF_HZ smooths
# the *speed* estimate itself; the original paper found this one rarely
# needs tuning away from 1.0.
MIN_CUTOFF_HZ = 1.0
BETA = 0.3
DERIVATIVE_CUTOFF_HZ = 1.0


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2 * math.pi * cutoff * dt
    return r / (r + 1)


def _exponential_smoothing(alpha: float, value: float, previous: float) -> float:
    return alpha * value + (1 - alpha) * previous


class _OneEuroFilter1D:
    """One Euro Filter for a single scalar signal channel."""

    def __init__(self, min_cutoff: float, beta: float, derivative_cutoff: float) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff
        self._x_prev: Optional[float] = None
        self._dx_prev = 0.0
        self._t_prev: Optional[float] = None

    def filter(self, value: float, timestamp_s: float) -> float:
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = value
            self._t_prev = timestamp_s
            return value

        dt = timestamp_s - self._t_prev
        if dt <= 0:
            # Out-of-order or duplicate timestamp -- hold the last filtered
            # value rather than dividing by a zero/negative dt.
            return self._x_prev

        dx = (value - self._x_prev) / dt
        alpha_d = _smoothing_factor(dt, self.derivative_cutoff)
        dx_hat = _exponential_smoothing(alpha_d, dx, self._dx_prev)

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        alpha = _smoothing_factor(dt, cutoff)
        x_hat = _exponential_smoothing(alpha, value, self._x_prev)

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = timestamp_s
        return x_hat


class LandmarkFilter:
    """
    Applies a One Euro Filter independently to each of a hand's landmark
    scalar channels (21 landmarks x/y/z = 63 channels). One instance must be
    kept per hand for the life of its connection: creating a fresh instance
    every frame defeats the point (no history to smooth against), and
    sharing one instance across two different hands would smear one hand's
    motion into the other's. See routers/translate.py's landmark_filters,
    keyed by handedness exactly like SessionAccuracyTracker.

    A hand that drops out and later reappears doesn't need special-case
    handling: the large resulting dt on the next sample pushes the adaptive
    cutoff so high that the filter output converges to the new raw value
    almost immediately (see _smoothing_factor -- alpha approaches 1 as dt
    grows), rather than dragging in stale history from before the gap.
    """

    def __init__(
        self,
        min_cutoff: float = MIN_CUTOFF_HZ,
        beta: float = BETA,
        derivative_cutoff: float = DERIVATIVE_CUTOFF_HZ,
    ) -> None:
        self._min_cutoff = min_cutoff
        self._beta = beta
        self._derivative_cutoff = derivative_cutoff
        self._channels: list[_OneEuroFilter1D] = []

    def filter_landmarks(
        self, landmarks: list[dict[str, Any]], timestamp_ms: float
    ) -> list[dict[str, float]]:
        """
        landmarks: 21 {x, y, z, ...} points (extra keys ignored, preserved
        only implicitly -- output points are plain {x, y, z} dicts, matching
        what predictor.raw_landmarks() already expects downstream).
        timestamp_ms: monotonic-ish per-connection clock (routers/
        translate.py uses received_at_ms) -- only deltas between consecutive
        calls matter, not absolute alignment with any other clock.
        """
        timestamp_s = timestamp_ms / 1000.0
        expected_channels = len(landmarks) * 3

        if len(self._channels) != expected_channels:
            # First call, or a malformed frame changed the point count --
            # either way, start fresh rather than indexing into a
            # mismatched channel list.
            self._channels = [
                _OneEuroFilter1D(self._min_cutoff, self._beta, self._derivative_cutoff)
                for _ in range(expected_channels)
            ]

        filtered: list[dict[str, float]] = []
        index = 0
        for point in landmarks:
            filtered_point: dict[str, float] = {}
            for axis in ("x", "y", "z"):
                filtered_point[axis] = self._channels[index].filter(
                    float(point.get(axis, 0.0)), timestamp_s
                )
                index += 1
            filtered.append(filtered_point)
        return filtered
