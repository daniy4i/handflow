# Adapted from nicknochnack/SignDETR under MIT License.
# https://github.com/nicknochnack/SignDETR -- workflow and pipeline
# structure follow SignDETR; the implementation itself was written
# independently for this project (no SignDETR source was copied).
# See THIRD_PARTY_NOTICES.md at the repo root.
"""Full evaluation run for a trained DETR gesture checkpoint.

Writes everything into ``runs/{run_id}/``:

    metrics.json          losses, per-class P/R/F1 + IoU stats, confusion
                          matrix + cross-class confusion rates, confidence
                          distributions, negative-image FP behavior,
                          latency (median / p95), failure-case counts
    detections.json       raw per-image predictions above --score-floor;
                          the input evaluation_report.py sweeps offline
    confusion_matrix.png  annotated GT x predicted matrix
    failure_cases/        annotated images: fn_missed/, confused/,
                          fp_background/, fp_negative/

Latency is measured per image at batch size 1 (that is what a realtime
UI experiences), after warmup, with device synchronization.

If ``data/detr/negative/images`` exists (hard negatives: no hands, faces
only, objects in hand, clutter -- collect with
``collect_images.py --split negative``), every negative image is scored
and false fires are attributed to their capture category via the split's
metadata.jsonl.

This script measures; it does not judge. The ship/no-ship verdict and
recommended threshold come from evaluation_report.py:

    python evaluate.py --checkpoint runs/train_xxx/best.pt
    python evaluation_report.py --run-dir runs/eval_xxx
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import cv2
import matplotlib

matplotlib.use("Agg")  # headless-safe: we only ever write PNGs
import matplotlib.pyplot as plt
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF

from ml.detr_gesture.config import (
    DEFAULT_DATA_ROOT,
    DEFAULT_RUNS_ROOT,
    IMAGENET_MEAN,
    IMAGENET_STD,
    LossWeights,
    resolve_device,
    save_json,
    split_dirs,
)
from ml.detr_gesture.dataset import DetrGestureDataset, collate_fn, list_image_files
from ml.detr_gesture.evaluation_report import (
    compute_metrics_at_threshold,
    confidence_distribution,
    latency_summary,
    match_image,
)
from ml.detr_gesture.loss import SetCriterion
from ml.detr_gesture.model import decode_predictions, load_checkpoint
from ml.detr_gesture.validate_dataset import print_report, validate_split

LATENCY_WARMUP_RUNS = 3
GT_COLOR = (80, 200, 80)     # BGR green
PRED_COLOR = (60, 60, 230)   # BGR red


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", default="test", choices=("train", "test"))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=None,
        help="metrics threshold; defaults to the one stored in the checkpoint",
    )
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument(
        "--score-floor",
        type=float,
        default=0.05,
        help="raw detections kept in detections.json for offline threshold sweeps",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="loss pass only")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--run-id", default=None, help="defaults to eval_<timestamp>")
    parser.add_argument("--run-dir", type=Path, default=None, help="overrides runs/<run-id>")
    parser.add_argument("--max-failure-images", type=int, default=60)
    parser.add_argument("--skip-negatives", action="store_true")
    return parser.parse_args()


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def preprocess_image(path: Path, image_size: int) -> torch.Tensor:
    """Identical to DetrGestureDataset preprocessing (comparability)."""
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        resized = TF.resize(rgb, [image_size, image_size])
    return TF.normalize(TF.to_tensor(resized), list(IMAGENET_MEAN), list(IMAGENET_STD))


def draw_failure(
    image_path: Path,
    gts: List[Dict[str, Any]],
    preds: List[Dict[str, Any]],
    classes: List[str],
    caption: str,
    out_path: Path,
) -> bool:
    canvas = cv2.imread(str(image_path))
    if canvas is None:
        return False
    height, width = canvas.shape[:2]

    def to_pixels(box):
        cx, cy, w, h = box
        return (
            int((cx - w / 2) * width),
            int((cy - h / 2) * height),
            int((cx + w / 2) * width),
            int((cy + h / 2) * height),
        )

    for gt in gts:
        x1, y1, x2, y2 = to_pixels(gt["box_cxcywh"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), GT_COLOR, 2)
        cv2.putText(canvas, f"GT {classes[gt['label_id']]}", (x1, max(16, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, GT_COLOR, 2, cv2.LINE_AA)
    for pred in preds:
        x1, y1, x2, y2 = to_pixels(pred["box_cxcywh"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), PRED_COLOR, 2)
        cv2.putText(canvas, f"{classes[pred['label_id']]} {pred['score']:.2f}",
                    (x1, min(height - 6, y2 + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, PRED_COLOR, 2, cv2.LINE_AA)
    cv2.putText(canvas, caption, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                (0, 200, 255), 2, cv2.LINE_AA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return True


def save_confusion_png(confusion: Dict[str, Any], out_path: Path,
                       confidence_threshold: float, iou_threshold: float) -> None:
    rows, cols, matrix = confusion["rows"], confusion["cols"], confusion["matrix"]
    grid = [[matrix[r][c] for c in cols] for r in rows]
    peak = max((v for row in grid for v in row), default=0)

    fig, ax = plt.subplots(figsize=(1.1 * len(cols) + 2.5, 0.85 * len(rows) + 2.5))
    image = ax.imshow(grid, cmap="Blues")
    ax.set_xticks(range(len(cols)), labels=cols, rotation=45, ha="right")
    ax.set_yticks(range(len(rows)), labels=rows)
    for i in range(len(rows)):
        for j in range(len(cols)):
            value = grid[i][j]
            if value:
                ax.text(j, i, str(value), ha="center", va="center",
                        color="white" if peak and value > peak * 0.6 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("ground truth")
    ax.set_title(f"confusion (class-agnostic IoU match) @ conf>={confidence_threshold}, IoU>={iou_threshold}")
    fig.colorbar(image, fraction=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    device = resolve_device(args.device)
    model, classes, payload = load_checkpoint(args.checkpoint, device)
    threshold = (
        args.confidence_threshold
        if args.confidence_threshold is not None
        else float(payload.get("default_confidence_threshold", 0.7))
    )

    report = validate_split(args.split, args.data_root, classes)
    if not report.ok:
        print_report(report)
        print(f"\n{args.split} split failed validation -- fix the errors above first.")
        return 1

    run_id = args.run_id or datetime.now().strftime("eval_%Y%m%d_%H%M%S")
    run_dir = args.run_dir or (DEFAULT_RUNS_ROOT / run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device}   run dir: {run_dir}")

    dirs = split_dirs(args.data_root, args.split)
    dataset = DetrGestureDataset(dirs["images"], dirs["labels"], len(classes), model.cfg.image_size)
    criterion = SetCriterion(len(classes), LossWeights()).to(device)

    # ── loss pass (batched) ──────────────────────────────────────────
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)
    loss_sums: Dict[str, float] = {}
    batches = 0
    with torch.no_grad():
        for images, targets in loader:
            losses = criterion(model(images.to(device)), targets)
            for key, value in losses.items():
                loss_sums[key] = loss_sums.get(key, 0.0) + float(value)
            batches += 1
    losses_avg = {key: round(value / max(batches, 1), 6) for key, value in loss_sums.items()}

    # ── detection + latency pass (batch=1: what a realtime UI sees) ──
    test_entries: List[Dict[str, Any]] = []
    latencies: List[float] = []
    with torch.no_grad():
        warmup = dataset[0][0].unsqueeze(0).to(device)
        for _ in range(LATENCY_WARMUP_RUNS):
            model(warmup)
        sync(device)
        for index in range(len(dataset)):
            tensor, target = dataset[index]
            batch = tensor.unsqueeze(0).to(device)
            started = time.perf_counter()
            outputs = model(batch)
            preds = decode_predictions(outputs, args.score_floor)[0]
            sync(device)
            latencies.append(time.perf_counter() - started)
            test_entries.append(
                {
                    "image": dataset.image_paths[index].name,
                    "gt": [
                        {"label_id": int(label), "box_cxcywh": [float(v) for v in box]}
                        for label, box in zip(target["labels"], target["boxes"])
                    ],
                    "preds": preds,
                }
            )

    # ── negative pass ────────────────────────────────────────────────
    negative_entries: List[Dict[str, Any]] = []
    negative_dirs = split_dirs(args.data_root, "negative")
    if not args.skip_negatives and negative_dirs["images"].is_dir():
        metadata_by_filename: Dict[str, Dict[str, Any]] = {}
        if negative_dirs["metadata"].exists():
            with open(negative_dirs["metadata"], "r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        row = json.loads(line)
                        filename = row.get("filename", "")
                        if filename:
                            metadata_by_filename[filename] = row
        negative_paths = list_image_files(negative_dirs["images"])
        with torch.no_grad():
            for path in negative_paths:
                tensor = preprocess_image(path, model.cfg.image_size).unsqueeze(0).to(device)
                preds = decode_predictions(model(tensor), args.score_floor)[0]
                row = metadata_by_filename.get(path.name, {})
                negative_entries.append(
                    {
                        "image": path.name,
                        "category": row.get("class_hint", "unknown"),
                        "source": row.get("source", "unknown"),
                        "generated": bool(row.get("generated", False)),
                        "limitation": row.get("limitation"),
                        "preds": preds,
                    }
                )
        print(f"negatives: scored {len(negative_entries)} images")
    else:
        print("negatives: none found (data/detr/negative/images) -- FP behavior will be UNMEASURED")

    # ── assemble artifacts ───────────────────────────────────────────
    detections: Dict[str, Any] = {
        "checkpoint": str(args.checkpoint),
        "classes": classes,
        "split": args.split,
        "iou_threshold": args.iou_threshold,
        "score_floor": args.score_floor,
        "device": str(device),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "test_images": test_entries,
        "negative_images": negative_entries,
    }
    metrics = compute_metrics_at_threshold(detections, threshold)
    latency = latency_summary(latencies)

    # ── failure cases to disk ────────────────────────────────────────
    per_bucket_cap = max(args.max_failure_images // 4, 5)
    saved = {"fn_missed": 0, "confused": 0, "fp_background": 0, "fp_negative": 0}
    totals = {"fn_missed": 0, "confused": 0, "fp_background": 0, "fp_negative": 0}
    failure_root = run_dir / "failure_cases"

    for entry in test_entries:
        preds = [p for p in entry["preds"] if p["score"] >= threshold]
        gts = entry["gt"]
        result = match_image(preds, gts, args.iou_threshold)
        image_path = dirs["images"] / entry["image"]

        buckets = []
        if result["missed_gts"]:
            names = ", ".join(classes[gts[g]["label_id"]] for g in result["missed_gts"])
            buckets.append(("fn_missed", f"MISSED: {names}"))
        confused = [(g, p) for g, p, _ in result["confusion_pairs"]
                    if gts[g]["label_id"] != preds[p]["label_id"]]
        if confused:
            g, p = confused[0]
            buckets.append(
                ("confused",
                 f"CONFUSED: gt={classes[gts[g]['label_id']]} pred={classes[preds[p]['label_id']]}")
            )
        if result["background_preds"]:
            buckets.append(("fp_background", "FALSE POSITIVE: fired where no GT exists"))

        for bucket, caption in buckets:
            totals[bucket] += 1
            if saved[bucket] < per_bucket_cap:
                out = failure_root / bucket / f"{Path(entry['image']).stem}.jpg"
                if draw_failure(image_path, gts, preds, classes, caption, out):
                    saved[bucket] += 1

    for entry in negative_entries:
        preds = [p for p in entry["preds"] if p["score"] >= threshold]
        if not preds:
            continue
        totals["fp_negative"] += 1
        if saved["fp_negative"] < per_bucket_cap:
            category = entry.get("category") or "unknown"
            out = failure_root / "fp_negative" / f"{category}__{Path(entry['image']).stem}.jpg"
            if draw_failure(negative_dirs["images"] / entry["image"], [], preds, classes,
                            f"FP ON NEGATIVE ({category})", out):
                saved["fp_negative"] += 1

    # ── write everything ─────────────────────────────────────────────
    with open(run_dir / "detections.json", "w", encoding="utf-8") as fh:
        json.dump(detections, fh)
    save_json(
        run_dir / "metrics.json",
        {
            "run_id": run_dir.name,
            "checkpoint": str(args.checkpoint),
            "split": args.split,
            "device": str(device),
            "created_at": detections["created_at"],
            "num_test_images": len(test_entries),
            "num_negative_images": len(negative_entries),
            "losses": losses_avg,
            "latency_batch1": latency,
            "confidence_distribution": confidence_distribution(detections),
            "failure_case_counts": {"total": totals, "saved_to_disk": saved},
            **metrics,
        },
    )
    save_confusion_png(metrics["confusion_matrix"], run_dir / "confusion_matrix.png",
                       threshold, args.iou_threshold)

    micro = metrics["micro"]
    print(f"\n=== evaluate: {Path(str(args.checkpoint)).name} on {args.split} "
          f"(conf>{threshold}, IoU>={args.iou_threshold}) ===")
    print(f"images: {len(test_entries)}   loss_total: {losses_avg.get('loss_total', 0.0):.4f}   "
          f"micro P/R/F1: {micro['precision']:.3f}/{micro['recall']:.3f}/{micro['f1']:.3f}")
    print(f"latency (batch=1, {device}): median {latency['median_ms']:.1f} ms, "
          f"p95 {latency['p95_ms']:.1f} ms")
    negatives = metrics["negatives"]
    if negatives["num_images"]:
        print(f"negative FP rate: {negatives['fp_image_rate']:.1%} "
              f"({negatives['fp_image_count']}/{negatives['num_images']} images)")
    print(f"failure cases: {totals} (saved: {saved})")
    print(f"\nartifacts in {run_dir}/")
    print(f"next: python evaluation_report.py --run-dir {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
