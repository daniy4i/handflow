# Adapted from nicknochnack/SignDETR under MIT License.
# https://github.com/nicknochnack/SignDETR -- workflow and pipeline
# structure follow SignDETR; the implementation itself was written
# independently for this project (no SignDETR source was copied).
# See THIRD_PARTY_NOTICES.md at the repo root.
"""Shared configuration for the DETR gesture sandbox.

Everything path-like defaults to living inside this sandbox directory so
the rest of the backend never has to know it exists.
"""
from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

SANDBOX_ROOT = Path(__file__).resolve().parent
CLASSES_PATH = SANDBOX_ROOT / "classes.json"
DEFAULT_DATA_ROOT = SANDBOX_ROOT / "data" / "detr"
DEFAULT_RUNS_ROOT = SANDBOX_ROOT / "runs"
DEFAULT_EXPORTS_ROOT = SANDBOX_ROOT / "exports"

IMAGE_SIZE = 224
# ImageNet statistics -- required because the ResNet-50 backbone is
# (optionally) initialized from ImageNet weights.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

VALID_SPLITS = ("train", "test")
# The negative split holds hard-negative images (no hands / distractors)
# used ONLY by evaluation to measure false-positive behavior. It has no
# labels folder -- by definition every image in it contains zero gestures.
NEGATIVE_SPLIT = "negative"

# Capture prompts for collect_images.py --split negative; stored as the
# metadata class_hint so evaluation can attribute false positives to a
# negative category.
NEGATIVE_CATEGORIES = (
    "no_hand",
    "random_hand_movement",
    "face_only",
    "object_in_hand",
    "bad_lighting",
    "background_clutter",
    "open_palm_not_signing",
    "phone_in_hand",
    "typing_keyboard",
    "hand_resting",
)

# These are the only DETR classes currently targeted for possible shipping.
# The remaining classes in classes.json stay experimental until enough real
# data and negative-split evaluation support them.
SHIPPABLE_GESTURES = ("hello", "thank_you", "i_love_you")
OPTIONAL_GESTURES = ("stop", "good", "okay")

REQUIRED_CAPTURE_METADATA_FIELDS = (
    "session_id",
    "signer_id_alias",
    "lighting",
    "background",
    "camera_distance",
    "hand_used",
    "clothing_note",
)

MIN_IMAGES_PER_SHIPPABLE_CLASS = {
    "train": 60,
    "test": 20,
}
MIN_NEGATIVE_IMAGES_PER_CATEGORY = 20


def load_classes(path: Optional[Path] = None) -> List[str]:
    """Load and sanity-check the class list. Order is load-bearing."""
    classes_path = Path(path) if path is not None else CLASSES_PATH
    with open(classes_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    classes = payload.get("classes")
    if not isinstance(classes, list) or not classes:
        raise ValueError(f"{classes_path}: 'classes' must be a non-empty list")
    if not all(isinstance(name, str) and name.strip() for name in classes):
        raise ValueError(f"{classes_path}: every class must be a non-empty string")
    if len(set(classes)) != len(classes):
        raise ValueError(f"{classes_path}: class names must be unique")
    return list(classes)


def split_dirs(data_root: Path, split: str) -> Dict[str, Path]:
    if split not in VALID_SPLITS + (NEGATIVE_SPLIT,):
        raise ValueError(
            f"split must be one of {VALID_SPLITS + (NEGATIVE_SPLIT,)}, got {split!r}"
        )
    base = Path(data_root) / split
    return {
        "base": base,
        "images": base / "images",
        "labels": base / "labels",
        "metadata": base / "metadata.jsonl",
        "classes_txt": base / "classes.txt",
    }


def resolve_device(preference: str = "auto") -> torch.device:
    """Pick cuda > mps > cpu, or honor an explicit preference."""
    if preference not in ("auto", "cuda", "mps", "cpu"):
        raise ValueError(f"unknown device preference {preference!r}")
    if preference == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if preference == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is not available")
    if preference == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("--device mps requested but MPS is not available")
    return torch.device(preference)


def set_seed(seed: int) -> None:
    """Best-effort determinism. Some CUDA kernels stay nondeterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@dataclass
class ModelConfig:
    """Architecture hyperparameters, saved into every checkpoint so
    evaluate/infer/realtime can rebuild the exact model without CLI flags."""

    num_classes: int
    num_queries: int = 12
    hidden_dim: int = 256
    nheads: int = 8
    num_encoder_layers: int = 4
    num_decoder_layers: int = 4
    dim_feedforward: int = 1024
    dropout: float = 0.1
    image_size: int = IMAGE_SIZE

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "ModelConfig":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        return cls(**{k: v for k, v in payload.items() if k in known})


@dataclass
class LossWeights:
    """Matching-cost and loss weights (DETR paper defaults)."""

    class_weight: float = 1.0
    bbox_weight: float = 5.0
    giou_weight: float = 2.0
    # Down-weight the abundant "no object" class in cross-entropy.
    eos_coef: float = 0.1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
        fh.write("\n")
