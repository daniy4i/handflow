"""
Standalone re-evaluation of an already-trained checkpoint. Re-derives the
same grouped train/val/test split train.py used (same seed, same
filtering), re-runs the test set through the model, and re-reports
metrics. Does NOT re-fit temperature — it loads whatever train.py already
saved to calibration.json, so this script is a way to double-check "does
the saved model still perform as reported," not a way to produce new
calibration numbers.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report

import eval_utils
from calibration import expected_calibration_error, softmax_probabilities
from handflow_net import HandFlowNet
from train import (
    CALIBRATION_PATH,
    CHECKPOINT_PATH,
    CONFUSION_MATRIX_JSON_PATH,
    CONFUSION_MATRIX_PATH,
    DATA_PATH,
    ENCODER_PATH,
    RANDOM_STATE,
    RESULTS_PATH,
    SCALER_PATH,
    get_device,
    load_data,
    predict_logits,
)


def load_calibration_temperature() -> float:
    if not CALIBRATION_PATH.exists():
        print(f"No calibration.json found at {CALIBRATION_PATH} — using temperature=1.0 (uncalibrated).")
        return 1.0
    data = json.loads(CALIBRATION_PATH.read_text())
    return float(data.get("temperature", 1.0))


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing landmarks dataset: {DATA_PATH}")
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Missing model checkpoint: {CHECKPOINT_PATH}")

    dataframe, dropped_classes = load_data()

    # Re-fitting the encoder/scaler here would silently diverge from what
    # the checkpoint was actually trained against if the dataset changed
    # since training. Load the ones train.py saved instead.
    with ENCODER_PATH.open("rb") as file:
        label_encoder = pickle.load(file)
    with SCALER_PATH.open("rb") as file:
        scaler = pickle.load(file)

    labels_raw = dataframe["label"].to_numpy()
    groups = dataframe["group_id"].to_numpy()
    features_raw = dataframe.drop(columns=["label", "group_id"]).to_numpy(dtype=np.float32)

    labels = label_encoder.transform(labels_raw).astype(np.int64)
    features = scaler.transform(features_raw).astype(np.float32)

    _, _, test_idx = eval_utils.grouped_stratified_split(
        features, labels, groups, random_state=RANDOM_STATE
    )
    x_test, y_test = features[test_idx], labels[test_idx]

    device = get_device()
    model = HandFlowNet.load(CHECKPOINT_PATH, map_location=device).to(device)

    temperature = load_calibration_temperature()
    test_logits = torch.from_numpy(predict_logits(model, x_test, device))
    test_probs = softmax_probabilities(test_logits, temperature=temperature)
    test_predictions = test_probs.argmax(axis=1)
    test_accuracy = accuracy_score(y_test, test_predictions)
    ece = expected_calibration_error(test_probs, test_predictions, y_test)

    print(f"Test accuracy: {test_accuracy * 100:.2f}% (n={len(y_test)})")
    print(f"Calibration temperature in use: {temperature:.4f} | Test-set ECE: {ece:.4f}")
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            test_predictions,
            labels=np.arange(len(label_encoder.classes_)),
            target_names=label_encoder.classes_,
            zero_division=0,
        )
    )

    per_class = eval_utils.per_class_accuracy(y_test, test_predictions, label_encoder.classes_)
    hard_pairs = eval_utils.hard_pair_accuracy(y_test, test_predictions, label_encoder)
    confusion = eval_utils.confusion_matrix_as_json(y_test, test_predictions, label_encoder.classes_)

    eval_utils.save_confusion_matrix_png(
        y_test, test_predictions, label_encoder.classes_, CONFUSION_MATRIX_PATH
    )
    eval_utils.save_results_json(CONFUSION_MATRIX_JSON_PATH, confusion)

    eval_utils.save_results_json(
        RESULTS_PATH,
        {
            "test_accuracy": round(float(test_accuracy), 4),
            "test_set_ece": round(float(ece), 4),
            "regenerated_by": "evaluate.py",
            "dataset": {
                "total_rows_after_filtering": int(len(dataframe)),
                "classes_kept": label_encoder.classes_.tolist(),
                "classes_dropped": dropped_classes,
                "test_rows": int(len(x_test)),
            },
            "per_class_accuracy": per_class,
            "hard_pair_accuracy": hard_pairs,
            "calibration": {"temperature": round(temperature, 4), "ece": round(float(ece), 4)},
        },
    )

    print(f"\nSaved confusion matrix to {CONFUSION_MATRIX_PATH} and {CONFUSION_MATRIX_JSON_PATH}")
    print(f"Saved metrics to {RESULTS_PATH}")

    if dropped_classes:
        print(
            f"\nNOTE: {len(dropped_classes)} class(es) are excluded from this model "
            f"for insufficient data: {sorted(dropped_classes)}"
        )


if __name__ == "__main__":
    main()
