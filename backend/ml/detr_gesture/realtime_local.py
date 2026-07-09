# Adapted from nicknochnack/SignDETR under MIT License.
# https://github.com/nicknochnack/SignDETR -- workflow and pipeline
# structure follow SignDETR; the implementation itself was written
# independently for this project (no SignDETR source was copied).
# See THIRD_PARTY_NOTICES.md at the repo root.
"""LOCAL-ONLY realtime webcam testing for a trained DETR gesture model.

============================ IMPORTANT ============================
This script exists to eyeball a checkpoint on a local machine. It is
NOT the production pipeline and must never be wired into the FastAPI
app or used as the web app's webcam source: the product's privacy
position is that video frames never leave the user's device, and a
server-side frame-based detector would break that. Any future
productization of this model requires an explicit opt-in design +
privacy-page update first.
===================================================================

Keys:
    q        quit
    + / =    raise confidence threshold by 0.05
    - / _    lower confidence threshold by 0.05
    s        save an annotated screenshot to runs/screenshots/

Every inference frame with detections prints one line: class,
confidence, bbox (normalized cxcywh), inference time, and FPS.

Class names come from the CHECKPOINT (what the model was actually
trained on); classes.json is loaded and cross-checked, with a loud
warning if the two have drifted apart.

Usage (from backend/ml/detr_gesture/, backend venv active):

    python realtime_local.py --checkpoint runs/best_model.pt --camera 0 --threshold 0.8
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import time
from datetime import datetime

import cv2
import torch

from ml.detr_gesture.config import (
    DEFAULT_RUNS_ROOT,
    IMAGENET_MEAN,
    IMAGENET_STD,
    load_classes,
    resolve_device,
)
from ml.detr_gesture.model import decode_predictions, load_checkpoint

WINDOW = "SIGNIFY detr sandbox -- realtime (LOCAL ONLY)"
BOX_COLOR = (80, 200, 80)  # BGR
THRESHOLD_STEP = 0.05
THRESHOLD_MIN, THRESHOLD_MAX = 0.05, 0.95
SCREENSHOT_DIR = DEFAULT_RUNS_ROOT / "screenshots"


def imshow_or_die(frame) -> None:
    try:
        cv2.imshow(WINDOW, frame)
    except cv2.error as exc:
        print("\nOpenCV preview failed -- the backend venv ships opencv-python-headless (no GUI).")
        print("For local preview scripts only, layer the GUI build into the venv:")
        print("  pip install opencv-python==4.10.0.84")
        print("Revert for parity with production with:")
        print("  pip install --force-reinstall opencv-python-headless==4.10.0.84")
        print(f"\noriginal error: {exc}")
        raise SystemExit(2)


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--confidence-threshold",
        "--threshold",
        dest="confidence_threshold",
        type=float,
        default=None,
        help="starting threshold; defaults to the one stored in the checkpoint. "
        "Adjustable live with +/- keys.",
    )
    parser.add_argument("--classes", type=Path, default=None, help="path to classes.json (cross-check)")
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "mps", "cpu"))
    parser.add_argument("--mirror", action="store_true", help="flip the preview horizontally")
    parser.add_argument(
        "--infer-every",
        type=int,
        default=1,
        help="run the model every Nth frame (draw last detections in between)",
    )
    parser.add_argument("--quiet", action="store_true", help="suppress per-detection console lines")
    args = parser.parse_args()

    device = resolve_device(args.device)
    model, classes, payload = load_checkpoint(args.checkpoint, device)
    threshold = (
        args.confidence_threshold
        if args.confidence_threshold is not None
        else float(payload.get("default_confidence_threshold", 0.7))
    )

    # The checkpoint's classes are authoritative (they're what the weights
    # mean); classes.json is cross-checked so drift gets caught early.
    declared = load_classes(args.classes)
    if declared != classes:
        print("=" * 70)
        print("WARNING: classes.json does not match this checkpoint's classes!")
        print(f"  classes.json: {declared}")
        print(f"  checkpoint:   {classes}")
        print("  Using the CHECKPOINT's classes for display. If classes.json")
        print("  changed since training, retrain before trusting labels.")
        print("=" * 70)

    print(f"device: {device}  classes: {classes}")
    print(f"confidence > {threshold:.2f}  (+/- to adjust, s screenshot, q quit)")

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        print(f"could not open camera id {args.camera}")
        return 1

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(3, 1, 1)
    size = model.cfg.image_size

    detections = []
    frame_index = 0
    fps = 0.0
    infer_ms = 0.0

    while True:
        started = time.time()
        ok, frame = capture.read()
        if not ok:
            print("camera read failed -- stopping.")
            break
        if args.mirror:
            frame = cv2.flip(frame, 1)

        if frame_index % max(args.infer_every, 1) == 0:
            rgb = cv2.cvtColor(cv2.resize(frame, (size, size)), cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0).to(device)
            tensor = ((tensor - mean) / std).unsqueeze(0)
            infer_start = time.perf_counter()
            with torch.no_grad():
                outputs = model(tensor)
            detections = decode_predictions(outputs, threshold)[0]
            sync(device)
            infer_ms = (time.perf_counter() - infer_start) * 1000.0

            if detections and not args.quiet:
                parts = [
                    f"{classes[d['label_id']]} {d['score']:.2f} "
                    f"cxcywh=({d['box_cxcywh'][0]:.2f},{d['box_cxcywh'][1]:.2f},"
                    f"{d['box_cxcywh'][2]:.2f},{d['box_cxcywh'][3]:.2f})"
                    for d in detections
                ]
                print(f"[{infer_ms:6.1f} ms | {fps:5.1f} fps | thr {threshold:.2f}] " + "; ".join(parts))
        frame_index += 1

        frame_h, frame_w = frame.shape[:2]
        for det in detections:
            cx, cy, w, h = det["box_cxcywh"]
            x1, y1 = int((cx - w / 2) * frame_w), int((cy - h / 2) * frame_h)
            x2, y2 = int((cx + w / 2) * frame_w), int((cy + h / 2) * frame_h)
            label = f"{classes[det['label_id']]} {det['score']:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), BOX_COLOR, 2)
            cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        BOX_COLOR, 2, cv2.LINE_AA)

        instant = 1.0 / max(time.time() - started, 1e-6)
        fps = instant if fps == 0.0 else 0.9 * fps + 0.1 * instant
        cv2.putText(
            frame,
            f"LOCAL SANDBOX -- not the production pipeline | {fps:.0f} fps | "
            f"{infer_ms:.0f} ms | thr {threshold:.2f} | q quit  +/- thr  s shot",
            (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 2, cv2.LINE_AA,
        )

        imshow_or_die(frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key in (ord("+"), ord("=")):
            threshold = min(round(threshold + THRESHOLD_STEP, 2), THRESHOLD_MAX)
            print(f"confidence threshold -> {threshold:.2f}")
        elif key in (ord("-"), ord("_")):
            threshold = max(round(threshold - THRESHOLD_STEP, 2), THRESHOLD_MIN)
            print(f"confidence threshold -> {threshold:.2f}")
        elif key == ord("s"):
            SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
            shot = SCREENSHOT_DIR / datetime.now().strftime("rt_%Y%m%d_%H%M%S_%f.jpg")
            cv2.imwrite(str(shot), frame)
            print(f"screenshot saved: {shot}")

    capture.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
