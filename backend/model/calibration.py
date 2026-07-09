from __future__ import annotations

import numpy as np
import torch
from torch import nn


def fit_temperature(
    logits: torch.Tensor,
    labels: torch.Tensor,
    max_iter: int = 50,
    lr: float = 0.01,
) -> float:
    """
    Fits a single scalar temperature T minimizing NLL of
    softmax(logits / T) against true labels (Guo et al. 2017, "On
    Calibration of Modern Neural Networks"). MUST be fit on a held-out set
    the model never trained on (validation, not train) — fitting on
    training data would just overfit T to the training distribution and
    tell you nothing about real-world confidence.
    """
    temperature = torch.nn.Parameter(torch.ones(1) * 1.5)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.LBFGS([temperature], lr=lr, max_iter=max_iter)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = criterion(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)

    fitted = float(temperature.detach().item())
    # Guard against pathological fits collapsing toward zero (which would
    # make softmax(logits/T) blow up to near-one-hot regardless of logits).
    return max(fitted, 0.05)


def softmax_probabilities(logits: torch.Tensor, temperature: float = 1.0) -> np.ndarray:
    with torch.no_grad():
        probabilities = torch.softmax(logits / temperature, dim=1)
    return probabilities.cpu().numpy()


def expected_calibration_error(
    probabilities: np.ndarray,
    predictions: np.ndarray,
    labels: np.ndarray,
    num_bins: int = 15,
) -> float:
    """
    Expected Calibration Error: bins predictions by confidence and, within
    each bin, compares average confidence to actual accuracy. A
    perfectly calibrated model has ECE = 0 — e.g. among all predictions
    made with ~80% confidence, ~80% should actually be correct.
    """
    confidences = probabilities[np.arange(len(predictions)), predictions]
    correctness = (predictions == labels).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, num_bins + 1)
    total = len(confidences)
    if total == 0:
        return 0.0

    ece = 0.0
    for bin_index in range(num_bins):
        lower, upper = bin_edges[bin_index], bin_edges[bin_index + 1]
        if bin_index == 0:
            in_bin = (confidences >= lower) & (confidences <= upper)
        else:
            in_bin = (confidences > lower) & (confidences <= upper)

        bin_count = int(np.sum(in_bin))
        if bin_count == 0:
            continue

        bin_confidence = float(np.mean(confidences[in_bin]))
        bin_accuracy = float(np.mean(correctness[in_bin]))
        ece += (bin_count / total) * abs(bin_confidence - bin_accuracy)

    return ece
