# Adapted from nicknochnack/SignDETR under MIT License.
# https://github.com/nicknochnack/SignDETR -- workflow and pipeline
# structure follow SignDETR; the implementation itself was written
# independently for this project (no SignDETR source was copied).
# See THIRD_PARTY_NOTICES.md at the repo root.
"""YOLO-format detection dataset for the DETR gesture sandbox.

Label format (one line per box, Label Studio "YOLO with images" export):

    <class_id> <cx> <cy> <w> <h>

with all four box values normalized to [0, 1] relative to the image. A
plain (non-letterboxed) resize to a square model input keeps normalized
boxes valid, because they scale with each axis independently.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as TF

from ml.detr_gesture.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

# (class_id, cx, cy, w, h)
YoloBox = Tuple[int, float, float, float, float]


def parse_yolo_label_line(line: str, num_classes: int) -> Optional[YoloBox]:
    """Parse one label line. Returns None for blank lines.

    Raises ValueError with a human-readable reason for anything invalid --
    the validator catches these per-line, the Dataset lets them propagate.
    """
    stripped = line.strip()
    if not stripped:
        return None

    parts = stripped.split()
    if len(parts) != 5:
        raise ValueError(f"expected 5 fields, got {len(parts)}: {stripped!r}")

    try:
        class_id = int(parts[0])
    except ValueError:
        raise ValueError(f"class id is not an integer: {parts[0]!r}")
    try:
        cx, cy, w, h = (float(v) for v in parts[1:])
    except ValueError:
        raise ValueError(f"bbox values are not numbers: {stripped!r}")

    if not 0 <= class_id < num_classes:
        raise ValueError(f"class id {class_id} out of range [0, {num_classes - 1}]")
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
        raise ValueError(f"center ({cx}, {cy}) outside [0, 1]")
    if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        raise ValueError(f"width/height ({w}, {h}) must be in (0, 1]")

    return class_id, cx, cy, w, h


def read_yolo_label_file(path: Path, num_classes: int) -> List[YoloBox]:
    boxes: List[YoloBox] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            try:
                parsed = parse_yolo_label_line(line, num_classes)
            except ValueError as exc:
                raise ValueError(f"{path.name}:{line_no}: {exc}") from exc
            if parsed is not None:
                boxes.append(parsed)
    return boxes


def list_image_files(images_dir: Path) -> List[Path]:
    return sorted(
        p for p in Path(images_dir).iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def label_path_for(image_path: Path, labels_dir: Path) -> Path:
    return Path(labels_dir) / (image_path.stem + ".txt")


class DetrGestureDataset(Dataset):
    """Pairs of (normalized image tensor, DETR-style target dict).

    Targets: {"labels": int64 [N], "boxes": float32 [N, 4] cxcywh in [0,1]}.
    A missing or empty label file yields zero boxes (a background image);
    run validate_dataset.py first if that should be treated as an error.
    """

    def __init__(
        self,
        images_dir: Path,
        labels_dir: Path,
        num_classes: int,
        image_size: int = IMAGE_SIZE,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.num_classes = num_classes
        self.image_size = image_size
        self.image_paths = list_image_files(self.images_dir)
        if not self.image_paths:
            raise ValueError(f"no images found in {self.images_dir}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        image_path = self.image_paths[index]
        with Image.open(image_path) as img:
            image = img.convert("RGB")
            image = TF.resize(image, [self.image_size, self.image_size])
        tensor = TF.to_tensor(image)
        tensor = TF.normalize(tensor, list(IMAGENET_MEAN), list(IMAGENET_STD))

        label_path = label_path_for(image_path, self.labels_dir)
        boxes: List[YoloBox] = []
        if label_path.exists():
            boxes = read_yolo_label_file(label_path, self.num_classes)

        if boxes:
            labels = torch.tensor([b[0] for b in boxes], dtype=torch.int64)
            coords = torch.tensor([b[1:] for b in boxes], dtype=torch.float32)
        else:
            labels = torch.zeros((0,), dtype=torch.int64)
            coords = torch.zeros((0, 4), dtype=torch.float32)

        return tensor, {"labels": labels, "boxes": coords}


def collate_fn(
    batch: List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]],
) -> Tuple[torch.Tensor, List[Dict[str, torch.Tensor]]]:
    """Stack images; keep per-image targets as a list (box counts vary)."""
    images = torch.stack([item[0] for item in batch], dim=0)
    targets = [item[1] for item in batch]
    return images, targets
