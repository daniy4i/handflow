"""
Tests for model/eval_utils.py: the grouped split (the actual fix for the
train/test leakage described in AUDIT_REPORT.md section 7.1), rare-class
filtering, class weighting, and the accuracy/confusion-matrix reporting
helpers. All synthetic — no trained model or real dataset needed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder

from model import eval_utils


def _synthetic_dataframe(class_group_counts: dict[str, int]) -> pd.DataFrame:
    rows = []
    group_id = 0
    rng = np.random.default_rng(0)
    for label, n_groups in class_group_counts.items():
        for _ in range(n_groups):
            base = rng.uniform(-1, 1, size=63).astype(np.float32)
            rows.append([label, group_id, *base.tolist()])
            mirrored = base.copy().reshape(21, 3)
            mirrored[:, 0] *= -1
            rows.append([label, group_id, *mirrored.reshape(-1).tolist()])
            group_id += 1

    columns = ["label", "group_id"] + [f"lm{i}_{axis}" for i in range(21) for axis in ("x", "y", "z")]
    return pd.DataFrame(rows, columns=columns)


def test_filter_rare_classes_drops_classes_below_threshold():
    dataframe = _synthetic_dataframe({"a": 50, "b": 50, "nothing": 3})

    filtered, dropped = eval_utils.filter_rare_classes(dataframe, min_groups=30)

    assert dropped == {"nothing": 3}
    assert set(filtered["label"].unique()) == {"a", "b"}


def test_filter_rare_classes_keeps_everything_above_threshold():
    dataframe = _synthetic_dataframe({"a": 40, "b": 35})

    filtered, dropped = eval_utils.filter_rare_classes(dataframe, min_groups=30)

    assert dropped == {}
    assert len(filtered) == len(dataframe)


def test_grouped_split_never_splits_a_group_across_train_val_test():
    dataframe = _synthetic_dataframe({"a": 60, "b": 60, "c": 60})
    labels_raw = dataframe["label"].to_numpy()
    groups = dataframe["group_id"].to_numpy()
    features = dataframe.drop(columns=["label", "group_id"]).to_numpy(dtype=np.float32)
    labels = LabelEncoder().fit_transform(labels_raw)

    train_idx, val_idx, test_idx = eval_utils.grouped_stratified_split(features, labels, groups)

    train_groups = set(groups[train_idx])
    val_groups = set(groups[val_idx])
    test_groups = set(groups[test_idx])

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)


def test_grouped_split_covers_every_row_exactly_once():
    dataframe = _synthetic_dataframe({"a": 60, "b": 60})
    labels_raw = dataframe["label"].to_numpy()
    groups = dataframe["group_id"].to_numpy()
    features = dataframe.drop(columns=["label", "group_id"]).to_numpy(dtype=np.float32)
    labels = LabelEncoder().fit_transform(labels_raw)

    train_idx, val_idx, test_idx = eval_utils.grouped_stratified_split(features, labels, groups)
    all_idx = np.concatenate([train_idx, val_idx, test_idx])

    assert len(all_idx) == len(set(all_idx.tolist()))  # no duplicates
    assert set(all_idx.tolist()) == set(range(len(dataframe)))  # full coverage


def test_grouped_split_is_roughly_80_10_10():
    dataframe = _synthetic_dataframe({"a": 200, "b": 200})
    labels_raw = dataframe["label"].to_numpy()
    groups = dataframe["group_id"].to_numpy()
    features = dataframe.drop(columns=["label", "group_id"]).to_numpy(dtype=np.float32)
    labels = LabelEncoder().fit_transform(labels_raw)

    train_idx, val_idx, test_idx = eval_utils.grouped_stratified_split(features, labels, groups)
    total = len(dataframe)

    assert 0.7 < len(train_idx) / total < 0.9
    assert 0.05 < len(val_idx) / total < 0.2
    assert 0.05 < len(test_idx) / total < 0.2


def test_class_weights_upweight_rarer_classes():
    label_encoder = LabelEncoder().fit(["a", "b", "c"])
    # 'a' is much rarer than 'b'/'c' in this training split.
    labels = np.array([0] * 10 + [1] * 100 + [2] * 100)

    weights = eval_utils.make_class_weights(labels, label_encoder, torch.device("cpu"))

    assert weights[0] > weights[1]
    assert weights[0] > weights[2]


def test_class_weights_boost_hard_pairs():
    # b/d is a hard pair; c is not paired with anything.
    label_encoder = LabelEncoder().fit(["b", "c", "d"])
    labels = np.array([0, 1, 2] * 50)  # balanced frequency

    weights = eval_utils.make_class_weights(labels, label_encoder, torch.device("cpu"))
    class_lookup = {name: i for i, name in enumerate(label_encoder.classes_)}

    assert weights[class_lookup["b"]] > weights[class_lookup["c"]]
    assert weights[class_lookup["d"]] > weights[class_lookup["c"]]


def test_per_class_accuracy_reports_none_for_missing_class():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    class_names = np.array(["a", "b", "c"])

    result = eval_utils.per_class_accuracy(y_true, y_pred, class_names)

    assert result["a"]["accuracy"] == 0.5
    assert result["b"]["accuracy"] == 1.0
    assert result["c"]["accuracy"] is None
    assert result["c"]["samples"] == 0


def test_hard_pair_accuracy_skips_pairs_not_in_the_label_set():
    label_encoder = LabelEncoder().fit(["b", "d"])  # only one HARD_PAIRS entry is fully present
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 0])

    result = eval_utils.hard_pair_accuracy(y_true, y_pred, label_encoder)

    assert result["b/d"]["accuracy"] == 0.5
    assert result["g/h"]["status"] == "skipped_missing_class"


def test_confusion_matrix_as_json_shape_matches_class_count():
    y_true = np.array([0, 1, 2, 2])
    y_pred = np.array([0, 1, 1, 2])
    class_names = np.array(["a", "b", "c"])

    result = eval_utils.confusion_matrix_as_json(y_true, y_pred, class_names)

    assert result["labels"] == ["a", "b", "c"]
    assert len(result["matrix"]) == 3
    assert all(len(row) == 3 for row in result["matrix"])


def test_save_and_reload_results_json(tmp_path):
    path = tmp_path / "results.json"
    eval_utils.save_results_json(path, {"accuracy": 0.5, "classes": ["a", "b"]})

    import json

    loaded = json.loads(path.read_text())
    assert loaded == {"accuracy": 0.5, "classes": ["a", "b"]}
