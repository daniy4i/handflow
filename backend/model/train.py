from __future__ import annotations

import copy
import pickle
import sys
from pathlib import Path

# Lets this script run regardless of the caller's working directory
# (`python train.py` from backend/model/, or `python backend/model/train.py`
# from the repo root) — see AUDIT_REPORT.md section 7.6.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

import eval_utils
from calibration import expected_calibration_error, fit_temperature, softmax_probabilities
from handflow_net import HandFlowNet


BACKEND_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BACKEND_DIR / "data" / "landmarks.csv"
MODEL_DIR = BACKEND_DIR / "model"
CHECKPOINT_PATH = MODEL_DIR / "handflow_asl.pth"
ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
CALIBRATION_PATH = MODEL_DIR / "calibration.json"
RESULTS_PATH = MODEL_DIR / "results.json"
CONFUSION_MATRIX_PATH = MODEL_DIR / "confusion_matrix.png"
CONFUSION_MATRIX_JSON_PATH = MODEL_DIR / "confusion_matrix.json"
TRAINING_CURVES_PATH = MODEL_DIR / "training_curves.png"
RANDOM_STATE = 42
BATCH_SIZE = 128
MAX_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 15


def load_data() -> tuple[pd.DataFrame, dict[str, int]]:
    dataframe = pd.read_csv(DATA_PATH)
    if "group_id" not in dataframe.columns:
        raise ValueError(
            "landmarks.csv has no group_id column — it was produced by an old "
            "version of extract_landmarks.py. Re-run "
            "backend/data/extract_landmarks.py to regenerate it; a grouped "
            "train/val/test split is not possible without it (see "
            "AUDIT_REPORT.md section 7.1 for why that matters)."
        )
    return eval_utils.filter_rare_classes(dataframe)


def fit_encoder_and_scaler(
    dataframe: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, LabelEncoder, StandardScaler]:
    labels = dataframe["label"].to_numpy()
    groups = dataframe["group_id"].to_numpy()
    features = dataframe.drop(columns=["label", "group_id"]).to_numpy(dtype=np.float32)

    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels).astype(np.int64)

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features).astype(np.float32)

    with ENCODER_PATH.open("wb") as file:
        pickle.dump(label_encoder, file)
    with SCALER_PATH.open("wb") as file:
        pickle.dump(scaler, file)

    return scaled_features, encoded_labels, groups, label_encoder, scaler


def make_loader(features: np.ndarray, labels: np.ndarray, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(torch.from_numpy(features), torch.from_numpy(labels))
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=shuffle)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run_epoch(
    model: HandFlowNet,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: Adam | None = None,
) -> tuple[float, float]:
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []

    for batch_features, batch_labels in loader:
        batch_features = batch_features.to(device)
        batch_labels = batch_labels.to(device)

        if is_training:
            optimizer.zero_grad()

        logits = model(batch_features)
        loss = criterion(logits, batch_labels)

        if is_training:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * batch_features.size(0)
        predictions.append(logits.argmax(dim=1).detach().cpu().numpy())
        targets.append(batch_labels.detach().cpu().numpy())

    y_pred = np.concatenate(predictions)
    y_true = np.concatenate(targets)
    average_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(y_true, y_pred)
    return average_loss, accuracy


def predict(model: HandFlowNet, features: np.ndarray, device: torch.device) -> np.ndarray:
    return predict_logits(model, features, device).argmax(axis=1)


def predict_logits(model: HandFlowNet, features: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    logits_batches: list[np.ndarray] = []
    loader = make_loader(features, np.zeros(len(features), dtype=np.int64), shuffle=False)

    with torch.no_grad():
        for batch_features, _ in loader:
            logits = model(batch_features.to(device))
            logits_batches.append(logits.cpu().numpy())

    return np.concatenate(logits_batches)


def save_training_curves(history: dict[str, list[float]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(epochs, history["train_loss"], label="Train loss")
    axes[0].plot(epochs, history["val_loss"], label="Val loss")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()

    axes[1].plot(epochs, history["train_acc"], label="Train accuracy")
    axes[1].plot(epochs, history["val_acc"], label="Val accuracy")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(TRAINING_CURVES_PATH)
    plt.close()


def print_suggestions(best_val_accuracy: float) -> None:
    if best_val_accuracy >= 0.90:
        return

    print("\nValidation accuracy did not reach 90%. Suggestions:")
    print("- Inspect missed detections and class imbalance, especially low-row classes.")
    print("- Tune MediaPipe extraction confidence or add image augmentations.")
    print("- Try a wider network, lower dropout, or longer patience.")
    print("- Remove or separately handle classes with very few extracted landmarks.")


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Missing landmarks dataset: {DATA_PATH}")

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    dataframe, dropped_classes = load_data()
    features, labels, groups, label_encoder, _ = fit_encoder_and_scaler(dataframe)

    train_idx, val_idx, test_idx = eval_utils.grouped_stratified_split(
        features, labels, groups, random_state=RANDOM_STATE
    )
    x_train, y_train = features[train_idx], labels[train_idx]
    x_val, y_val = features[val_idx], labels[val_idx]
    x_test, y_test = features[test_idx], labels[test_idx]

    train_loader = make_loader(x_train, y_train, shuffle=True)
    val_loader = make_loader(x_val, y_val, shuffle=False)

    device = get_device()
    print(f"Using device: {device}")
    print(f"Classes kept: {len(label_encoder.classes_)} (dropped: {sorted(dropped_classes) or 'none'})")
    print(
        f"Dataset split (grouped by source image, no group crosses a split): "
        f"train={len(x_train)}, val={len(x_val)}, test={len(x_test)}"
    )

    model = HandFlowNet(
        num_classes=len(label_encoder.classes_),
        labels=label_encoder.classes_.tolist(),
    ).to(device)
    class_weights = eval_utils.make_class_weights(y_train, label_encoder, device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }
    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    epochs_without_improvement = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        train_loss, train_accuracy = run_epoch(model, train_loader, criterion, device, optimizer)
        with torch.no_grad():
            val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device)

        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_accuracy)
        history["val_acc"].append(val_accuracy)

        print(
            f"Epoch {epoch:03d} | loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"train_acc={train_accuracy * 100:.2f}% | val_acc={val_accuracy * 100:.2f}% | "
            f"lr={current_lr:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            best_state = copy.deepcopy(model.state_dict())
            model.save(CHECKPOINT_PATH)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
            print(f"Early stopping at epoch {epoch}.")
            break

    model.load_state_dict(best_state)
    model.eval()

    # --- Temperature scaling: fit on validation logits, never on train or test. ---
    val_logits = torch.from_numpy(predict_logits(model, x_val, device))
    val_labels_tensor = torch.from_numpy(y_val)
    temperature = fit_temperature(val_logits, val_labels_tensor)

    val_probs_uncalibrated = softmax_probabilities(val_logits, temperature=1.0)
    val_probs_calibrated = softmax_probabilities(val_logits, temperature=temperature)
    val_preds = val_probs_uncalibrated.argmax(axis=1)
    ece_before = expected_calibration_error(val_probs_uncalibrated, val_preds, y_val)
    ece_after = expected_calibration_error(val_probs_calibrated, val_preds, y_val)

    print(f"\nCalibration: fitted temperature={temperature:.4f}")
    print(f"  Expected Calibration Error before scaling: {ece_before:.4f}")
    print(f"  Expected Calibration Error after scaling:  {ece_after:.4f}")

    eval_utils.save_results_json(
        CALIBRATION_PATH,
        {
            "temperature": round(temperature, 4),
            "ece_before": round(ece_before, 4),
            "ece_after": round(ece_after, 4),
            "fitted_on": "validation_split",
            "note": (
                "Not a model-reported confidence — a post-hoc scalar fit to "
                "minimize NLL on the validation split. Applied as "
                "softmax(logits / temperature) at inference time."
            ),
        },
    )

    # --- Final test-set report (test set touched for the first and only time here). ---
    test_logits = torch.from_numpy(predict_logits(model, x_test, device))
    test_probs = softmax_probabilities(test_logits, temperature=temperature)
    test_predictions = test_probs.argmax(axis=1)
    test_accuracy = accuracy_score(y_test, test_predictions)

    print("\nClassification report (test set):")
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
    save_training_curves(history)

    eval_utils.save_results_json(
        RESULTS_PATH,
        {
            "test_accuracy": round(float(test_accuracy), 4),
            "best_val_accuracy": round(float(best_val_accuracy), 4),
            "epochs_trained": len(history["train_loss"]),
            "dataset": {
                "total_rows_after_filtering": int(len(dataframe)),
                "classes_kept": label_encoder.classes_.tolist(),
                "classes_dropped": dropped_classes,
                "train_rows": int(len(x_train)),
                "val_rows": int(len(x_val)),
                "test_rows": int(len(x_test)),
                "split_method": "StratifiedGroupKFold, grouped by source image "
                "(original + mirrored row never split across train/val/test)",
            },
            "per_class_accuracy": per_class,
            "hard_pair_accuracy": hard_pairs,
            "calibration": {
                "temperature": round(temperature, 4),
                "ece_before": round(ece_before, 4),
                "ece_after": round(ece_after, 4),
            },
        },
    )

    print(
        f"\nBest val accuracy: {best_val_accuracy * 100:.2f}% | "
        f"Test accuracy: {test_accuracy * 100:.2f}%"
    )
    if dropped_classes:
        print(
            f"NOTE: {len(dropped_classes)} class(es) were dropped for insufficient data "
            f"and are NOT part of this model: {sorted(dropped_classes)}"
        )
    print_suggestions(best_val_accuracy)
    print(f"\nSaved: {CHECKPOINT_PATH}, {ENCODER_PATH}, {SCALER_PATH}, {CALIBRATION_PATH}, {RESULTS_PATH}")


if __name__ == "__main__":
    main()
