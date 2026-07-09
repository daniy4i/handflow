"""
Tests for model/calibration.py's temperature scaling and ECE computation —
pure math, no trained model needed, so these run regardless of whether a
real checkpoint is present.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from model.calibration import (
    expected_calibration_error,
    fit_temperature,
    softmax_probabilities,
)


def test_fit_temperature_softens_overconfident_logits():
    # Large-magnitude logits are a textbook overconfident model: softmax
    # puts ~100% mass on the argmax regardless of whether it's right.
    torch.manual_seed(0)
    num_classes = 5
    labels = torch.randint(0, num_classes, (200,))
    # Correct class gets a big logit, others near zero — but only ~70% of
    # the time correct, so the model is confidently wrong 30% of the time.
    logits = torch.randn(200, num_classes) * 0.5
    correct_mask = torch.rand(200) < 0.7
    for i in range(200):
        target = labels[i] if correct_mask[i] else (labels[i] + 1) % num_classes
        logits[i, target] += 8.0

    temperature = fit_temperature(logits, labels)

    # An overconfident model needs T > 1 to soften its probabilities.
    assert temperature > 1.0


def test_fit_temperature_stays_near_one_for_well_calibrated_logits():
    # Small, near-zero logits are already close to uniform/well-behaved;
    # fitting shouldn't need to move temperature far from 1.
    torch.manual_seed(0)
    num_classes = 4
    labels = torch.randint(0, num_classes, (200,))
    logits = torch.zeros(200, num_classes)
    for i in range(200):
        logits[i, labels[i]] = 0.3  # mild, not overconfident

    temperature = fit_temperature(logits, labels)

    assert 0.3 < temperature < 3.0  # sanity bounds, not pinned to an exact value


def test_softmax_probabilities_sum_to_one():
    logits = torch.tensor([[2.0, 1.0, 0.1], [0.5, 0.5, 0.5]])
    probabilities = softmax_probabilities(logits, temperature=1.0)

    assert probabilities.shape == (2, 3)
    np.testing.assert_allclose(probabilities.sum(axis=1), [1.0, 1.0], atol=1e-6)


def test_higher_temperature_reduces_max_confidence():
    logits = torch.tensor([[5.0, 0.0, 0.0]])

    low_t = softmax_probabilities(logits, temperature=1.0)
    high_t = softmax_probabilities(logits, temperature=5.0)

    assert high_t.max() < low_t.max()


def test_ece_is_zero_for_perfect_calibration():
    # 100 predictions all made at exactly 70% confidence, and exactly 70%
    # of them are actually correct — textbook perfect calibration.
    num_classes = 2
    predictions = np.zeros(100, dtype=np.int64)
    labels = np.array([0] * 70 + [1] * 30, dtype=np.int64)
    probabilities = np.zeros((100, num_classes))
    probabilities[:, 0] = 0.7
    probabilities[:, 1] = 0.3

    ece = expected_calibration_error(probabilities, predictions, labels, num_bins=10)

    assert ece == pytest.approx(0.0, abs=1e-9)


def test_ece_is_high_for_overconfident_predictions():
    # 100 predictions all made at 99% confidence, but only 50% are correct
    # — badly overconfident, should produce a large ECE.
    num_classes = 2
    predictions = np.zeros(100, dtype=np.int64)
    labels = np.array([0] * 50 + [1] * 50, dtype=np.int64)
    probabilities = np.zeros((100, num_classes))
    probabilities[:, 0] = 0.99
    probabilities[:, 1] = 0.01

    ece = expected_calibration_error(probabilities, predictions, labels, num_bins=10)

    assert ece > 0.3
