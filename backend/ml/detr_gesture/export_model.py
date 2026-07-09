# Part of the SignDETR-inspired DETR gesture sandbox (see
# THIRD_PARTY_NOTICES.md at the repo root). Original helper for this
# project -- SignDETR has no direct equivalent.
"""Package a training checkpoint into a self-contained inference bundle.

The bundle strips optimizer state and pins down everything a future
consumer needs (class names, architecture config, preprocessing contract,
default confidence threshold) in one .pt plus a human-readable JSON
sidecar. Optionally also traces a TorchScript module.

This prepares for a possible future integration; nothing in the
production backend loads these bundles today.

Usage (from backend/ml/detr_gesture/, backend venv active):

    python export_model.py --checkpoint runs/train_xxx/best.pt
    python export_model.py --checkpoint runs/train_xxx/best.pt --torchscript
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
from datetime import datetime, timezone

import torch
from torch import nn

from ml.detr_gesture.config import (
    DEFAULT_EXPORTS_ROOT,
    IMAGENET_MEAN,
    IMAGENET_STD,
    save_json,
)
from ml.detr_gesture.model import load_checkpoint


class TraceWrapper(nn.Module):
    """torch.jit.trace can't return dicts; expose a (logits, boxes) tuple."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor):
        outputs = self.model(images)
        return outputs["pred_logits"], outputs["pred_boxes"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--torchscript",
        action="store_true",
        help="also trace a TorchScript module (experimental)",
    )
    args = parser.parse_args()

    # Export on CPU so the bundle loads anywhere.
    device = torch.device("cpu")
    model, classes, payload = load_checkpoint(args.checkpoint, device)

    output = args.output or (DEFAULT_EXPORTS_ROOT / "detr_gesture_export.pt")
    output.parent.mkdir(parents=True, exist_ok=True)

    meta = {
        "format": "signify-detr-gesture-export-v1",
        "classes": classes,
        "model_config": model.cfg.to_dict(),
        "default_confidence_threshold": float(payload.get("default_confidence_threshold", 0.7)),
        "preprocessing": {
            "input": "RGB, resized (non-letterboxed) to image_size x image_size",
            "scale": "pixels / 255.0",
            "normalize_mean": list(IMAGENET_MEAN),
            "normalize_std": list(IMAGENET_STD),
        },
        "outputs": {
            "pred_logits": "[batch, num_queries, num_classes + 1], last class = no-object",
            "pred_boxes": "[batch, num_queries, 4] cxcywh normalized to [0, 1]",
        },
        "source_checkpoint": args.checkpoint.name,
        "source_epoch": int(payload.get("epoch", -1)),
        "exported_at": datetime.now(timezone.utc).isoformat(),
    }

    torch.save({**meta, "state_dict": model.state_dict()}, output)
    save_json(output.with_suffix(".json"), meta)
    print(f"bundle written to {output}")
    print(f"metadata sidecar: {output.with_suffix('.json')}")

    if args.torchscript:
        wrapper = TraceWrapper(model).eval()
        example = torch.randn(1, 3, model.cfg.image_size, model.cfg.image_size)
        with torch.no_grad():
            traced = torch.jit.trace(wrapper, example)
        ts_path = output.with_suffix(".torchscript.pt")
        traced.save(str(ts_path))
        print(f"torchscript trace: {ts_path} (experimental -- verify outputs before relying on it)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
