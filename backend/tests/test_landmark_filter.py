"""
Tests for model/landmark_filter.py's OneEuroFilter-based LandmarkFilter.
"""
from __future__ import annotations

import math

import pytest

from model.landmark_filter import LandmarkFilter, _OneEuroFilter1D


def _point(x: float, y: float = 0.5, z: float = 0.0) -> dict[str, float]:
    return {"x": x, "y": y, "z": z}


def _flat_landmarks(x: float = 0.5) -> list[dict[str, float]]:
    return [_point(x) for _ in range(21)]


class TestOneEuroFilter1D:
    def test_first_sample_passes_through_unfiltered(self):
        filt = _OneEuroFilter1D(min_cutoff=1.0, beta=0.3, derivative_cutoff=1.0)
        assert filt.filter(0.42, timestamp_s=0.0) == 0.42

    def test_constant_signal_stays_constant(self):
        filt = _OneEuroFilter1D(min_cutoff=1.0, beta=0.3, derivative_cutoff=1.0)
        for i in range(30):
            result = filt.filter(0.5, timestamp_s=i * (1 / 30))
        assert result == pytest.approx(0.5, abs=1e-9)

    def test_smooths_high_frequency_jitter_around_a_held_value(self):
        """
        A held pose with small alternating sensor noise (simulating
        real-world jitter on a stationary hand) should be smoothed toward
        the true center value much more than the raw jitter amplitude.
        """
        filt = _OneEuroFilter1D(min_cutoff=1.0, beta=0.3, derivative_cutoff=1.0)
        dt = 1 / 30
        jitter = 0.02
        outputs = []
        for i in range(60):
            noisy = 0.5 + (jitter if i % 2 == 0 else -jitter)
            outputs.append(filt.filter(noisy, timestamp_s=i * dt))

        steady_state = outputs[-10:]
        max_deviation = max(abs(v - 0.5) for v in steady_state)
        assert max_deviation < jitter * 0.5

    def test_responds_quickly_to_a_fast_intentional_move(self):
        """
        A clean, sustained jump to a new value (a real hand movement, not
        noise) must be tracked, not permanently lagged behind -- the
        adaptive cutoff should let the filter converge within a small
        number of frames once the new value is held.
        """
        filt = _OneEuroFilter1D(min_cutoff=1.0, beta=0.3, derivative_cutoff=1.0)
        dt = 1 / 30
        t = 0.0
        for _ in range(15):
            filt.filter(0.2, timestamp_s=t)
            t += dt

        for _ in range(15):
            result = filt.filter(0.8, timestamp_s=t)
            t += dt

        assert result == pytest.approx(0.8, abs=0.01)

    def test_large_time_gap_snaps_to_the_new_value_instead_of_dragging_stale_history(self):
        """
        A hand that drops out and reappears seconds later must not have its
        filter output dragged toward stale pre-gap history -- the adaptive
        cutoff should widen enough with a large dt that the new sample
        dominates almost immediately.
        """
        filt = _OneEuroFilter1D(min_cutoff=1.0, beta=0.3, derivative_cutoff=1.0)
        filt.filter(0.1, timestamp_s=0.0)

        result = filt.filter(0.9, timestamp_s=5.0)  # 5-second gap

        # Not an exact snap (the derivative term still applies), but the
        # adaptive cutoff should land the overwhelming majority of the way
        # to the new value in this one sample rather than barely nudging
        # toward it the way a fixed-alpha low-pass filter would.
        assert result == pytest.approx(0.9, abs=0.03)
        assert result > 0.8

    def test_non_positive_dt_holds_last_value_without_crashing(self):
        filt = _OneEuroFilter1D(min_cutoff=1.0, beta=0.3, derivative_cutoff=1.0)
        filt.filter(0.3, timestamp_s=1.0)

        result = filt.filter(0.9, timestamp_s=1.0)  # duplicate timestamp, dt == 0

        assert result == 0.3
        assert not math.isnan(result)


class TestLandmarkFilter:
    def test_first_frame_passes_through_unchanged(self):
        landmark_filter = LandmarkFilter()
        landmarks = _flat_landmarks(0.5)

        result = landmark_filter.filter_landmarks(landmarks, timestamp_ms=0)

        assert result == landmarks

    def test_returns_21_points_shaped_like_the_input(self):
        landmark_filter = LandmarkFilter()
        result = landmark_filter.filter_landmarks(_flat_landmarks(), timestamp_ms=0)

        assert len(result) == 21
        assert all(set(point) == {"x", "y", "z"} for point in result)

    def test_each_landmark_channel_is_filtered_independently(self):
        """
        Landmark 0 (wrist) jittering must not leak into landmark 8 (index
        fingertip)'s filtered output -- each of the 63 channels needs its
        own filter state.
        """
        landmark_filter = LandmarkFilter()
        dt_ms = 1000 / 30

        for i in range(20):
            landmarks = [
                _point(0.5 + (0.05 if index == 0 and i % 2 == 0 else 0.0))
                for index in range(21)
            ]
            result = landmark_filter.filter_landmarks(landmarks, timestamp_ms=i * dt_ms)

        # Landmark 8 never moved -- its filtered value must still read 0.5,
        # regardless of landmark 0's jitter.
        assert result[8]["x"] == pytest.approx(0.5, abs=1e-9)

    def test_reduces_jitter_amplitude_on_a_held_gesture(self):
        landmark_filter = LandmarkFilter()
        dt_ms = 1000 / 30
        jitter = 0.015
        last_result = None

        for i in range(60):
            noisy_x = 0.5 + (jitter if i % 2 == 0 else -jitter)
            last_result = landmark_filter.filter_landmarks(_flat_landmarks(noisy_x), timestamp_ms=i * dt_ms)

        assert abs(last_result[0]["x"] - 0.5) < jitter * 0.5

    def test_recovers_gracefully_from_a_point_count_change(self):
        landmark_filter = LandmarkFilter()
        landmark_filter.filter_landmarks(_flat_landmarks(), timestamp_ms=0)

        # A malformed frame with the wrong point count must not raise or
        # corrupt subsequent, well-formed frames.
        short = [_point(0.5) for _ in range(5)]
        result = landmark_filter.filter_landmarks(short, timestamp_ms=33)
        assert len(result) == 5

        recovered = landmark_filter.filter_landmarks(_flat_landmarks(0.6), timestamp_ms=66)
        assert len(recovered) == 21
