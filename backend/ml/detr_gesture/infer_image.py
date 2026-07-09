# Adapted from nicknochnack/SignDETR under MIT License.
# https://github.com/nicknochnack/SignDETR -- workflow and pipeline
# structure follow SignDETR; the implementation itself was written
# independently for this project (no SignDETR source was copied).
# See THIRD_PARTY_NOTICES.md at the repo root.
"""Run a trained checkpoint on a single image.

Prints detections as JSON and writes an annotated copy next to the input
(or to --output). Preprocessing matches dataset.py exactly (PIL resize +
ImageNet normalization) so results are comparable to evaluation.

Usage (from backend/ml/detr_gesture/, backend venv active):

    python infer_image.py --image path/to/shot.jpg --checkpoint runs/train_xxx/final.pt
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json

import cv2
import torch
from PIL import Image
from torchvision.transforms import functional as TF

from ml.detr_gesture.config import IMAGENET_MEAN, IMAGENET_STD, resolve_device
from ml.detr_gesture.model import decode_predictions, load_checkpoint

BOX_COLOR = (80, 200, 80)  # BGR


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=None,
        help="defaults to the threshold stored in the checkpoint",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, classes, payload = load_checkpoint(args.checkpoint, device)
    threshold = (
        args.confidence_threshold
        if args.confidence_threshold is not None
        else float(payload.get("default_confidence_threshold", 0.7))
    )

    with Image.open(args.image) as img:
        rgb = img.convert("RGB")
        resized = TF.resize(rgb, [model.cfg.image_size, model.cfg.image_size])
    tensor = TF.normalize(TF.to_tensor(resized), list(IMAGENET_MEAN), list(IMAGENET_STD))

    with torch.no_grad():
        outputs = model(tensor.unsqueeze(0).to(device))
    detections = decode_predictions(outputs, threshold)[0]

    named = [
        {
            "class": classes[det["label_id"]],
            "score": round(det["score"], 4),
            "box_cxcywh": [round(v, 4) for v in det["box_cxcywh"]],
        }
        for det in detections
    ]
    print(json.dumps({"image": str(args.image), "confidence_threshold": threshold, "detections": named}, indent=2))

    canvas = cv2.imread(str(args.image))
    if canvas is None:
        print("warning: OpenCV could not re-read the image; skipping annotated output")
        return 0
    frame_h, frame_w = canvas.shape[:2]
    for det in detections:
        cx, cy, w, h = det["box_cxcywh"]
        x1, y1 = int((cx - w / 2) * frame_w), int((cy - h / 2) * frame_h)
        x2, y2 = int((cx + w / 2) * frame_w), int((cy + h / 2) * frame_h)
        label = f"{classes[det['label_id']]} {det['score']:.2f}"
        cv2.rectangle(canvas, (x1, y1), (x2, y2), BOX_COLOR, 2)
        cv2.putText(canvas, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, BOX_COLOR, 2, cv2.LINE_AA)

    output = args.output or args.image.with_name(args.image.stem + "_pred.jpg")
    cv2.imwrite(str(output), canvas)
    print(f"annotated image written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
