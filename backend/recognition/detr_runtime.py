"""Low-level runtime for the exported DETR gesture model.

Production-safe by construction:

  - NOTHING loads at import time; the model artifact is read lazily on
    first inference and the loader is import-side-effect free.
  - No webcam access, no OpenCV (not even imported), no GUI, no loops.
  - Raw frames are never logged and never persisted -- log lines and
    exception messages carry shapes/dtypes only, and no reference to the
    input array survives the call (temporary tensors are deleted in a
    ``finally`` block).
  - ``torch.load(weights_only=True)`` refuses pickled code, so pointing
    DETR_MODEL_BUNDLE_PATH at an untrusted .pt cannot execute anything.

The artifact format is the bundle written by
``ml/detr_gesture/export_model.py`` (``signify-detr-gesture-export-v1``),
which pins the architecture config, class names, preprocessing contract,
and a default confidence threshold.

Detections are returned at a low fixed score floor; the ENGINE
(engines/detr_gesture_engine.py) applies the configured confidence
threshold. Keeping the floor here lets the threshold change without
reloading the model.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torchvision.transforms import functional as TF

from ml.detr_gesture.config import IMAGENET_MEAN, IMAGENET_STD, ModelConfig, resolve_device
from ml.detr_gesture.model import DetrGestureNet, decode_predictions

logger = logging.getLogger(__name__)

EXPORT_FORMAT = "signify-detr-gesture-export-v1"
# Raw detections below this are discarded inside the runtime; the engine
# filters the rest against the configured threshold.
SCORE_FLOOR = 0.05
MIN_IMAGE_DIM = 32


class DetrRuntimeError(RuntimeError):
    """Artifact missing/corrupt or inference impossible. Messages are safe
    to surface to clients and never contain frame data."""


class FrameValidationError(ValueError):
    """The input array is not an acceptable frame. Messages describe
    shape/dtype only -- never pixel content."""


def validate_frame(image: Any, max_image_dim: int) -> None:
    if not isinstance(image, np.ndarray):
        raise FrameValidationError(
            f"expected a numpy ndarray, got {type(image).__name__}"
        )
    if image.ndim != 3 or image.shape[2] != 3:
        raise FrameValidationError(
            f"expected an HxWx3 image, got shape {tuple(image.shape)}"
        )
    if image.dtype != np.uint8:
        raise FrameValidationError(
            f"expected dtype uint8 (0-255 RGB), got {image.dtype}"
        )
    height, width = image.shape[:2]
    if height < MIN_IMAGE_DIM or width < MIN_IMAGE_DIM:
        raise FrameValidationError(
            f"image {width}x{height} is below the {MIN_IMAGE_DIM}px minimum"
        )
    if height > max_image_dim or width > max_image_dim:
        raise FrameValidationError(
            f"image {width}x{height} exceeds the {max_image_dim}px limit"
        )


class DetrRuntime:
    """Holds one loaded model + device and runs locked, timed inference."""

    def __init__(self, model_path: Path, device_preference: str = "auto") -> None:
        path = Path(model_path)
        if not path.exists():
            raise DetrRuntimeError(f"model artifact not found at {path}")
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:  # corrupt/foreign file -- keep message safe
            raise DetrRuntimeError(f"could not load model artifact at {path}: {exc}") from exc
        if payload.get("format") != EXPORT_FORMAT:
            raise DetrRuntimeError(
                f"unsupported artifact format {payload.get('format')!r} at {path} -- "
                "export one with ml/detr_gesture/export_model.py"
            )

        self.device = resolve_device(device_preference)
        cfg = ModelConfig.from_dict(payload["model_config"])
        self.classes: List[str] = list(payload["classes"])
        if cfg.num_classes != len(self.classes):
            raise DetrRuntimeError("artifact corrupt: num_classes does not match class list")
        self.default_threshold = float(payload.get("default_confidence_threshold", 0.7))
        self.image_size = cfg.image_size

        model = DetrGestureNet(cfg, pretrained_backbone=False)
        model.load_state_dict(payload["state_dict"])
        model.to(self.device)
        model.eval()
        self._model = model
        # One model instance shared across request threads; PyTorch eager
        # forward on a single module is not guaranteed thread-safe.
        self._lock = threading.Lock()
        self._mean = torch.tensor(IMAGENET_MEAN, device=self.device).view(3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, device=self.device).view(3, 1, 1)
        logger.info(
            "DETR runtime loaded: %d classes, device=%s, input=%dpx",
            len(self.classes), self.device, self.image_size,
        )

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elif self.device.type == "mps":
            torch.mps.synchronize()

    def infer(self, image: np.ndarray) -> Tuple[List[Dict[str, Any]], float]:
        """RGB uint8 HxWx3 -> (raw detections above SCORE_FLOOR, inference ms).

        The caller validates the frame first (validate_frame). No copy of
        the frame or any intermediate tensor outlives this call.
        """
        tensor = None
        outputs = None
        try:
            with self._lock:
                started = time.perf_counter()
                tensor = torch.from_numpy(np.ascontiguousarray(image))
                tensor = tensor.permute(2, 0, 1).float().div_(255.0).to(self.device)
                # antialias matches the PIL-based training preprocessing
                # closely enough for parity (see ml/detr_gesture/dataset.py).
                tensor = TF.resize(tensor, [self.image_size, self.image_size], antialias=True)
                tensor = ((tensor - self._mean) / self._std).unsqueeze(0)
                with torch.no_grad():
                    outputs = self._model(tensor)
                detections = decode_predictions(outputs, SCORE_FLOOR)[0]
                self._sync()
                inference_ms = (time.perf_counter() - started) * 1000.0
            return detections, inference_ms
        finally:
            # Requirement: delete temporary buffers after inference. Python
            # refcounting frees these immediately; the explicit dels make
            # the no-retention contract visible and lint-checkable.
            del tensor
            del outputs
