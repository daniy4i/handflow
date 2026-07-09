"""
Standalone letter-classification inference.

Usable two ways:
  1. As a library: `from model.inference import HandFlowInference` (or
     `from .inference import HandFlowInference` from within the package) —
     this is what model/predictor.py uses for the live WebSocket path.
  2. As a CLI: `python inference.py landmarks.json` where the file contains
     a flat list of 63 floats or a nested 21x3 list of [x, y, z] points.

Either way, the actual math (normalize -> scale -> forward -> temperature
-> softmax -> top-k) lives in exactly one place, so the live app and any
offline/manual testing can never silently drift apart.
"""
from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    from .handflow_net import HandFlowNet
except ImportError:  # running as a standalone script, not part of a package
    from handflow_net import HandFlowNet


MODEL_DIR = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT_PATH = MODEL_DIR / "handflow_asl.pth"
DEFAULT_SCALER_PATH = MODEL_DIR / "scaler.pkl"
DEFAULT_ENCODER_PATH = MODEL_DIR / "label_encoder.pkl"
DEFAULT_CALIBRATION_PATH = MODEL_DIR / "calibration.json"
UNCALIBRATED_TEMPERATURE = 1.0


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """
    landmarks: (21, 3) raw MediaPipe landmark coordinates.

    Wrist-relative, max-abs scaled. Must exactly match
    backend/data/extract_landmarks.py's normalize_landmarks() — if this
    drifts from what the model was trained on, predictions silently
    degrade with no error to signal it.
    """
    if landmarks.shape != (21, 3):
        raise ValueError(f"Expected landmarks shaped (21, 3), got {landmarks.shape}")

    wrist = landmarks[0].copy()
    normalized = landmarks - wrist
    scale = float(np.max(np.abs(normalized)))
    if scale > 0:
        normalized = normalized / scale

    return normalized.reshape(-1).astype(np.float32)


def load_calibration_temperature(path: Path = DEFAULT_CALIBRATION_PATH) -> float:
    if not path.exists():
        return UNCALIBRATED_TEMPERATURE
    try:
        data = json.loads(path.read_text())
        return float(data.get("temperature", UNCALIBRATED_TEMPERATURE))
    except (json.JSONDecodeError, OSError, TypeError, ValueError):
        return UNCALIBRATED_TEMPERATURE


class HandFlowInference:
    """Loads the trained checkpoint once; call predict() per landmark frame."""

    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_CHECKPOINT_PATH,
        scaler_path: Path = DEFAULT_SCALER_PATH,
        encoder_path: Path = DEFAULT_ENCODER_PATH,
        calibration_path: Path = DEFAULT_CALIBRATION_PATH,
        device: str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = HandFlowNet.load(checkpoint_path, map_location=self.device).to(self.device)
        self.model.eval()

        with scaler_path.open("rb") as file:
            self.scaler = pickle.load(file)
        with encoder_path.open("rb") as file:
            self.label_encoder = pickle.load(file)

        self.temperature = load_calibration_temperature(calibration_path)
        self._feature_buffer = np.zeros((1, 63), dtype=np.float32)

    def _prepare_features(self, landmarks: np.ndarray | list) -> np.ndarray:
        array = np.asarray(landmarks, dtype=np.float32).reshape(21, 3)
        features = normalize_landmarks(array)
        np.copyto(self._feature_buffer[0], features)
        return self.scaler.transform(self._feature_buffer, copy=False).astype(np.float32, copy=False)

    def predict(self, landmarks: np.ndarray | list, top_k: int = 3) -> dict[str, Any]:
        """
        landmarks: a (21, 3) array, or anything reshape-able to it (e.g. a
        flat 63-length list).

        Returns:
            {
                "prediction": str,       # top-1 predicted class label
                "confidence": float,     # top-1 calibrated probability
                "top_3": [{"label": str, "confidence": float}, ...],
            }
        """
        scaled = self._prepare_features(landmarks)
        inputs = torch.from_numpy(scaled).to(self.device)

        with torch.no_grad():
            logits = self.model(inputs)
            calibrated_logits = logits / self.temperature
            probabilities = torch.softmax(calibrated_logits, dim=1).squeeze(0)
            k = min(top_k, probabilities.numel())
            confidences, indices = torch.topk(probabilities, k=k)

        labels = self.label_encoder.inverse_transform(indices.cpu().numpy())
        top_predictions = [
            {"label": str(label), "confidence": round(float(confidence), 4)}
            for label, confidence in zip(labels, confidences.cpu().numpy())
        ]

        return {
            "prediction": top_predictions[0]["label"] if top_predictions else "",
            "confidence": top_predictions[0]["confidence"] if top_predictions else 0.0,
            "top_3": top_predictions,
        }

    def predict_batch(
        self, landmarks_batch: list[np.ndarray | list], top_k: int = 3
    ) -> list[dict[str, Any]]:
        """
        Batched counterpart to predict(): stacks every item's landmarks into
        a single (N, 63) tensor and runs HandFlowNet once for the whole
        batch, instead of once per item — the actual point of this method,
        since with N=2 (two tracked hands) that halves the number of
        forward passes per frame.

        Safe to batch despite HandFlowNet's leading BatchNorm1d layer: in
        eval() mode (see __init__ above) BatchNorm uses frozen running
        statistics, not the current batch's statistics, so each row's
        output depends only on that row's own input — identical to calling
        predict() once per item. (Verified: see
        tests/test_inference.py::test_predict_batch_matches_sequential_predict.)

        landmarks_batch: N items, each a (21, 3) array or anything
        reshape-able to it.

        Returns: N result dicts, in the same order as the input, each
        shaped exactly like predict()'s return value.
        """
        if not landmarks_batch:
            return []

        batch_size = len(landmarks_batch)
        features = np.zeros((batch_size, 63), dtype=np.float32)
        for row, landmarks in enumerate(landmarks_batch):
            array = np.asarray(landmarks, dtype=np.float32).reshape(21, 3)
            features[row] = normalize_landmarks(array)

        scaled = self.scaler.transform(features).astype(np.float32, copy=False)
        inputs = torch.from_numpy(scaled).to(self.device)

        with torch.no_grad():
            logits = self.model(inputs)
            calibrated_logits = logits / self.temperature
            probabilities = torch.softmax(calibrated_logits, dim=1)
            k = min(top_k, probabilities.shape[1])
            confidences, indices = torch.topk(probabilities, k=k, dim=1)

        indices_np = indices.cpu().numpy()
        confidences_np = confidences.cpu().numpy()

        results: list[dict[str, Any]] = []
        for row in range(batch_size):
            labels = self.label_encoder.inverse_transform(indices_np[row])
            top_predictions = [
                {"label": str(label), "confidence": round(float(confidence), 4)}
                for label, confidence in zip(labels, confidences_np[row])
            ]
            results.append(
                {
                    "prediction": top_predictions[0]["label"] if top_predictions else "",
                    "confidence": top_predictions[0]["confidence"] if top_predictions else 0.0,
                    "top_3": top_predictions,
                }
            )

        return results


def _load_landmarks_from_file(path: str) -> np.ndarray:
    data = json.loads(Path(path).read_text())
    array = np.asarray(data, dtype=np.float32)
    return array.reshape(21, 3)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run HandFlowNet inference on a single landmark frame.",
    )
    parser.add_argument(
        "landmarks_json",
        help="Path to a JSON file: a flat list of 63 floats, or a nested 21x3 list of [x, y, z].",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    landmarks = _load_landmarks_from_file(args.landmarks_json)
    inference = HandFlowInference()
    result = inference.predict(landmarks)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
