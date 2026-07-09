# Adapted from nicknochnack/SignDETR under MIT License.
# https://github.com/nicknochnack/SignDETR -- workflow and pipeline
# structure follow SignDETR; the implementation itself was written
# independently for this project (no SignDETR source was copied).
# See THIRD_PARTY_NOTICES.md at the repo root.
"""Train the DETR gesture detector on locally collected + labeled data.

The dataset is validated before anything else runs; fix validator errors
(see validate_dataset.py) rather than training on a broken split.

Usage (from backend/ml/detr_gesture/, backend venv active):

    python train.py --epochs 60 --batch-size 8
    python train.py --checkpoint runs/train_xxx/final.pt --epochs 80   # resume

Loss values are NOT accuracy claims -- run evaluate.py against a
checkpoint for real detection metrics.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import time
from datetime import datetime, timezone
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from ml.detr_gesture.config import (
    DEFAULT_DATA_ROOT,
    DEFAULT_RUNS_ROOT,
    LossWeights,
    ModelConfig,
    load_classes,
    resolve_device,
    save_json,
    set_seed,
    split_dirs,
)
from ml.detr_gesture.dataset import DetrGestureDataset, collate_fn
from ml.detr_gesture.loss import SetCriterion
from ml.detr_gesture.model import DetrGestureNet, save_checkpoint
from ml.detr_gesture.validate_dataset import print_report, validate_split

GRAD_CLIP_NORM = 0.1  # DETR default


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4, help="transformer/head learning rate")
    parser.add_argument("--lr-backbone", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--checkpoint", type=Path, default=None, help="resume from this checkpoint")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--num-queries", type=int, default=12)
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.7,
        help="stored in checkpoints as the default for downstream inference",
    )
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--classes", type=Path, default=None, help="path to classes.json")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--no-pretrained-backbone",
        action="store_true",
        help="skip the ImageNet-initialized ResNet-50 (mainly for offline/CI use)",
    )
    return parser.parse_args()


def run_epoch(
    model: DetrGestureNet,
    criterion: SetCriterion,
    loader: DataLoader,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer],
) -> Dict[str, float]:
    """One pass over the loader. Trains when an optimizer is given."""
    training = optimizer is not None
    model.train(training)
    sums: Dict[str, float] = {}
    batches = 0
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images = images.to(device)
            outputs = model(images)
            losses = criterion(outputs, targets)
            if training:
                optimizer.zero_grad()
                losses["loss_total"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
                optimizer.step()
            for key, value in losses.items():
                sums[key] = sums.get(key, 0.0) + float(value.detach())
            batches += 1
    return {key: value / max(batches, 1) for key, value in sums.items()}


def main() -> int:
    args = parse_args()
    classes = load_classes(args.classes)

    # Gate on dataset health before touching the GPU.
    train_report = validate_split("train", args.data_root, classes)
    if not train_report.ok:
        print_report(train_report)
        print("\ntrain split failed validation -- fix the errors above first.")
        return 1
    test_report = validate_split("test", args.data_root, classes)
    has_val = test_report.ok
    if not has_val:
        print("note: test split missing/invalid -- training without validation loss.")
        print("      (run validate_dataset.py --split test for details)")

    set_seed(args.seed)
    device = resolve_device(args.device)
    if device.type == "mps":
        # torch 2.5.x: nn.MultiheadAttention's BACKWARD crashes on MPS with
        # "view size is not compatible with input tensor's size and stride"
        # (reproduced with bare logits.sum().backward(); the math SDPA
        # kernel does not help). Inference is unaffected -- evaluate.py,
        # infer_image.py, and realtime_local.py stay MPS-capable -- so only
        # training falls back.
        print("MPS training disabled: torch 2.5 MultiheadAttention backward crashes on MPS.")
        print("Training on CPU instead; evaluation/inference remain MPS-accelerated.")
        device = torch.device("cpu")
    print(f"device: {device}")

    # Resume takes its architecture from the checkpoint, not the CLI, so a
    # resumed run can't silently change num_queries mid-training.
    start_epoch = 0
    resume_payload = None
    if args.checkpoint is not None:
        resume_payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        if list(resume_payload["classes"]) != classes:
            print(
                f"checkpoint classes {resume_payload['classes']} != classes.json {classes}; refusing to resume."
            )
            return 1
        cfg = ModelConfig.from_dict(resume_payload["model_config"])
        start_epoch = int(resume_payload.get("epoch", -1)) + 1
        print(f"resuming from {args.checkpoint} at epoch {start_epoch} (architecture from checkpoint)")
    else:
        cfg = ModelConfig(num_classes=len(classes), num_queries=args.num_queries)

    model = DetrGestureNet(cfg, pretrained_backbone=not args.no_pretrained_backbone)
    if resume_payload is not None:
        model.load_state_dict(resume_payload["model_state_dict"])
    model.to(device)

    loss_weights = LossWeights()
    criterion = SetCriterion(cfg.num_classes, loss_weights).to(device)

    backbone_params = [p for n, p in model.named_parameters() if n.startswith("backbone.")]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": args.lr_backbone},
            {"params": other_params, "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )
    if resume_payload is not None and "optimizer_state_dict" in resume_payload:
        optimizer.load_state_dict(resume_payload["optimizer_state_dict"])

    train_dirs = split_dirs(args.data_root, "train")
    train_dataset = DetrGestureDataset(train_dirs["images"], train_dirs["labels"], len(classes), cfg.image_size)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
    )
    val_loader: Optional[DataLoader] = None
    if has_val:
        test_dirs = split_dirs(args.data_root, "test")
        val_dataset = DetrGestureDataset(test_dirs["images"], test_dirs["labels"], len(classes), cfg.image_size)
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn,
            pin_memory=device.type == "cuda",
        )

    output_dir = args.output_dir or (
        DEFAULT_RUNS_ROOT / datetime.now().strftime("train_%Y%m%d_%H%M%S")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"output dir: {output_dir}")
    print(f"train images: {len(train_dataset)}" + (f", val images: {len(val_loader.dataset)}" if val_loader else ""))

    save_json(
        output_dir / "train_config.json",
        {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "classes": classes,
            "model_config": cfg.to_dict(),
            "loss_weights": loss_weights.to_dict(),
            "device": str(device),
            "torch_version": torch.__version__,
            "train_images": len(train_dataset),
            "val_images": len(val_loader.dataset) if val_loader else 0,
        },
    )

    history: List[Dict[str, object]] = []
    best_val = float("inf")

    def checkpoint_to(path: Path, epoch: int) -> None:
        save_checkpoint(
            path,
            model,
            classes,
            epoch,
            args.confidence_threshold,
            optimizer=optimizer,
            extra={"pretrained_backbone": not args.no_pretrained_backbone},
        )

    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        train_metrics = run_epoch(model, criterion, train_loader, device, optimizer)
        val_metrics = (
            run_epoch(model, criterion, val_loader, device, optimizer=None)
            if val_loader is not None
            else None
        )
        elapsed = time.time() - started

        line = (
            f"epoch {epoch + 1:>4}/{args.epochs}  "
            f"train {train_metrics['loss_total']:.4f} "
            f"(ce {train_metrics['loss_ce']:.4f} bbox {train_metrics['loss_bbox']:.4f} giou {train_metrics['loss_giou']:.4f})"
        )
        if val_metrics is not None:
            line += f"  val {val_metrics['loss_total']:.4f}"
        line += f"  [{elapsed:.1f}s]"
        print(line)

        history.append({"epoch": epoch + 1, "train": train_metrics, "val": val_metrics, "seconds": round(elapsed, 2)})
        save_json(output_dir / "metrics.json", history)

        if (epoch + 1) % args.save_every == 0:
            checkpoint_to(output_dir / f"checkpoint_epoch{epoch + 1:04d}.pt", epoch)
        if val_metrics is not None and val_metrics["loss_total"] < best_val:
            best_val = val_metrics["loss_total"]
            checkpoint_to(output_dir / "best.pt", epoch)

    checkpoint_to(output_dir / "final.pt", args.epochs - 1)
    print(f"\ndone. final checkpoint: {output_dir / 'final.pt'}")
    if val_loader is not None:
        print(f"best val loss_total: {best_val:.4f} (best.pt)")
    print("losses are not accuracy -- run evaluate.py for detection metrics:")
    print(f"  python evaluate.py --checkpoint {output_dir / 'final.pt'} --split test")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
