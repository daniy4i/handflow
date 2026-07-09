"""
Tests for model/inference.py. normalize_landmarks() and
load_calibration_temperature() are pure functions tested directly.
HandFlowInference.predict() is tested structurally (shape, bounds,
ordering) against whatever checkpoint is actually present in model/ —
these assertions hold regardless of which specific model version is
loaded, so they keep passing across retrains.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from model.inference import (
    DEFAULT_CALIBRATION_PATH,
    DEFAULT_CHECKPOINT_PATH,
    HandFlowInference,
    load_calibration_temperature,
    normalize_landmarks,
)


def test_normalize_landmarks_centers_wrist_at_origin():
    landmarks = np.random.default_rng(0).uniform(0, 1, size=(21, 3)).astype(np.float32)
    normalized = normalize_landmarks(landmarks).reshape(21, 3)

    assert np.allclose(normalized[0], 0.0)


def test_normalize_landmarks_scales_to_unit_max_abs():
    landmarks = np.random.default_rng(1).uniform(0, 1, size=(21, 3)).astype(np.float32)
    normalized = normalize_landmarks(landmarks).reshape(21, 3)

    assert np.isclose(np.max(np.abs(normalized)), 1.0)


def test_normalize_landmarks_rejects_wrong_shape():
    with pytest.raises(ValueError):
        normalize_landmarks(np.zeros((10, 3), dtype=np.float32))


def test_normalize_landmarks_handles_degenerate_all_zero_input():
    # All landmarks at the wrist position — scale would be 0. Must not
    # divide by zero / produce NaNs.
    landmarks = np.zeros((21, 3), dtype=np.float32)
    normalized = normalize_landmarks(landmarks)

    assert not np.any(np.isnan(normalized))


def test_load_calibration_temperature_defaults_to_one_when_missing(tmp_path):
    missing_path = tmp_path / "does_not_exist.json"

    assert load_calibration_temperature(missing_path) == 1.0


def test_load_calibration_temperature_reads_saved_value(tmp_path):
    calibration_path = tmp_path / "calibration.json"
    calibration_path.write_text(json.dumps({"temperature": 2.35}))

    assert load_calibration_temperature(calibration_path) == pytest.approx(2.35)


def test_load_calibration_temperature_falls_back_on_malformed_file(tmp_path):
    calibration_path = tmp_path / "calibration.json"
    calibration_path.write_text("not valid json{{{")

    assert load_calibration_temperature(calibration_path) == 1.0


@pytest.fixture(scope="module")
def inference() -> HandFlowInference:
    if not DEFAULT_CHECKPOINT_PATH.exists():
        pytest.skip("No trained checkpoint present — run model/train.py first.")
    return HandFlowInference()


def test_predict_returns_a_known_class_label(inference: HandFlowInference):
    landmarks = np.random.default_rng(2).uniform(-1, 1, size=(21, 3)).astype(np.float32)

    result = inference.predict(landmarks)

    assert result["prediction"] in set(inference.label_encoder.classes_)


def test_predict_confidence_is_a_valid_probability(inference: HandFlowInference):
    landmarks = np.random.default_rng(3).uniform(-1, 1, size=(21, 3)).astype(np.float32)

    result = inference.predict(landmarks)

    assert 0.0 <= result["confidence"] <= 1.0


def test_predict_top3_is_sorted_descending_and_consistent_with_top1(inference: HandFlowInference):
    landmarks = np.random.default_rng(4).uniform(-1, 1, size=(21, 3)).astype(np.float32)

    result = inference.predict(landmarks, top_k=3)
    confidences = [entry["confidence"] for entry in result["top_3"]]

    assert confidences == sorted(confidences, reverse=True)
    assert result["top_3"][0]["label"] == result["prediction"]
    assert result["top_3"][0]["confidence"] == result["confidence"]


def test_predict_accepts_a_flat_63_length_list(inference: HandFlowInference):
    flat = np.random.default_rng(5).uniform(-1, 1, size=63).astype(np.float32).tolist()

    result = inference.predict(flat)

    assert result["prediction"] in set(inference.label_encoder.classes_)


def test_predict_is_deterministic_for_the_same_input(inference: HandFlowInference):
    landmarks = np.random.default_rng(6).uniform(-1, 1, size=(21, 3)).astype(np.float32)

    first = inference.predict(landmarks)
    second = inference.predict(landmarks)

    assert first == second


def test_uses_the_saved_calibration_temperature_if_present(inference: HandFlowInference):
    expected = load_calibration_temperature(DEFAULT_CALIBRATION_PATH)
    assert inference.temperature == expected


def test_predict_batch_matches_sequential_predict(inference: HandFlowInference):
    """
    HandFlowNet's first layer is BatchNorm1d (see model/handflow_net.py). In
    eval() mode BatchNorm uses frozen running statistics rather than the
    current batch's statistics, so this must hold regardless of what else
    is in the batch -- if a future change ever put the model in train()
    mode, or added a batch-dependent layer, this is the test that would
    catch it (two hands' predictions silently depending on each other).
    """
    rng = np.random.default_rng(7)
    items = [rng.uniform(-1, 1, size=(21, 3)).astype(np.float32) for _ in range(2)]

    sequential = [inference.predict(item) for item in items]
    batched = inference.predict_batch(items)

    assert batched == sequential


def test_predict_batch_empty_input_returns_empty_list(inference: HandFlowInference):
    assert inference.predict_batch([]) == []


def test_predict_batch_single_item_matches_predict(inference: HandFlowInference):
    landmarks = np.random.default_rng(8).uniform(-1, 1, size=(21, 3)).astype(np.float32)

    assert inference.predict_batch([landmarks]) == [inference.predict(landmarks)]
