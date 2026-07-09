from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

HARD_PAIRS = [
    ("b", "d"),
    ("g", "h"),
    ("m", "n"),
    ("r", "u"),
    ("v", "w"),
    ("a", "e"),
    ("s", "a"),
]

# A class needs at least this many distinct source images (groups) to
# support any meaningful held-out evaluation. Below this, don't pretend a
# held-out test slice for that class means anything — drop it and say so.
MIN_GROUPS_PER_CLASS = 30


def filter_rare_classes(
    dataframe: pd.DataFrame,
    min_groups: int = MIN_GROUPS_PER_CLASS,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Drops classes with too few distinct source images to reasonably split
    into train/val/test. Returns the filtered dataframe and a dict of
    {label: group_count} for whatever got dropped, so callers can report
    it loudly rather than silently shipping an unevaluated class.
    """
    group_counts = dataframe.groupby("label")["group_id"].nunique()
    dropped = {
        str(label): int(count) for label, count in group_counts.items() if count < min_groups
    }

    if dropped:
        print(
            f"\nDropping classes with fewer than {min_groups} distinct source images "
            "(too few to support a real held-out evaluation):"
        )
        for label, count in dropped.items():
            print(f"  {label!r}: only {count} source image(s) had a hand successfully detected")

    kept_mask = ~dataframe["label"].isin(dropped.keys())
    return dataframe.loc[kept_mask].reset_index(drop=True), dropped


def grouped_stratified_split(
    features: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Splits into train/val/test (~80/10/10) such that no group (a source
    image's original + horizontally-mirrored row pair) ever appears on
    both sides of a split. Plain row-random splitting would let a mirror
    pair straddle train/test, letting the model "see" a near-duplicate of
    a test example during training and inflating reported accuracy — see
    AUDIT_REPORT.md section 7.1. Returns integer index arrays into the
    original (features, labels, groups) arrays.
    """
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=random_state)
    train_idx, temp_idx = next(outer.split(features, labels, groups))

    inner = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=random_state)
    val_inner_idx, test_inner_idx = next(
        inner.split(features[temp_idx], labels[temp_idx], groups[temp_idx])
    )

    val_idx = temp_idx[val_inner_idx]
    test_idx = temp_idx[test_inner_idx]

    return train_idx, val_idx, test_idx


def make_class_weights(
    labels: np.ndarray,
    label_encoder: LabelEncoder,
    device: torch.device,
    hard_pair_boost: float = 1.5,
) -> torch.Tensor:
    """
    Inverse-frequency class weights (normalized to mean 1.0), with an
    additional multiplicative boost for letters that are visually
    confusable with another letter (HARD_PAIRS) — e.g. B/D, M/N. This
    both corrects for the dataset's general ~2x class imbalance and gives
    extra training signal specifically on the pairs most likely to be
    mistaken for each other.
    """
    num_classes = len(label_encoder.classes_)
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    counts[counts == 0] = 1.0  # shouldn't happen post-filter_rare_classes, but stay finite if it does
    inverse_freq = counts.sum() / (num_classes * counts)
    weights = inverse_freq / inverse_freq.mean()

    class_lookup = {str(label).lower(): int(index) for index, label in enumerate(label_encoder.classes_)}
    for class_one, class_two in HARD_PAIRS:
        if class_one not in class_lookup or class_two not in class_lookup:
            continue
        weights[class_lookup[class_one]] *= hard_pair_boost
        weights[class_lookup[class_two]] *= hard_pair_boost

    return torch.tensor(weights, dtype=torch.float32, device=device)


def per_class_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: np.ndarray,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for index, class_name in enumerate(class_names):
        mask = y_true == index
        if not np.any(mask):
            result[str(class_name)] = {"accuracy": None, "samples": 0}
            continue
        accuracy = float(accuracy_score(y_true[mask], y_pred[mask]))
        result[str(class_name)] = {"accuracy": round(accuracy, 4), "samples": int(mask.sum())}
    return result


def hard_pair_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_encoder: LabelEncoder,
) -> dict[str, Any]:
    class_lookup = {str(label).lower(): int(index) for index, label in enumerate(label_encoder.classes_)}
    result: dict[str, Any] = {}

    for class_one, class_two in HARD_PAIRS:
        key = f"{class_one}/{class_two}"
        if class_one not in class_lookup or class_two not in class_lookup:
            result[key] = {"status": "skipped_missing_class"}
            continue

        indices = [class_lookup[class_one], class_lookup[class_two]]
        mask = np.isin(y_true, indices)
        if not np.any(mask):
            result[key] = {"status": "no_samples"}
            continue

        pair_accuracy = float(accuracy_score(y_true[mask], y_pred[mask]))
        confusion_rate = float(
            np.mean((y_true[mask] != y_pred[mask]) & np.isin(y_pred[mask], indices))
        )
        result[key] = {
            "accuracy": round(pair_accuracy, 4),
            "within_pair_confusion_rate": round(confusion_rate, 4),
            "samples": int(mask.sum()),
        }

    return result


def confusion_matrix_as_json(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: np.ndarray,
) -> dict[str, Any]:
    labels_idx = np.arange(len(class_names))
    matrix = confusion_matrix(y_true, y_pred, labels=labels_idx)
    return {
        "labels": [str(name) for name in class_names],
        "matrix": matrix.tolist(),
    }


def save_confusion_matrix_png(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: np.ndarray,
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    labels_idx = np.arange(len(class_names))
    matrix = confusion_matrix(y_true, y_pred, labels=labels_idx)

    plt.figure(figsize=(16, 14))
    sns.heatmap(matrix, annot=False, cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.title("HANDFLOW ASL Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def save_results_json(path: Path, results: dict[str, Any]) -> None:
    path.write_text(json.dumps(results, indent=2, default=str))
