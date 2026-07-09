# Adapted from nicknochnack/SignDETR under MIT License.
# https://github.com/nicknochnack/SignDETR -- workflow and pipeline
# structure follow SignDETR; the implementation itself was written
# independently for this project (no SignDETR source was copied).
# See THIRD_PARTY_NOTICES.md at the repo root.
"""Collect webcam training/test images for the DETR gesture sandbox.

Cycles through every class in classes.json, capturing either
automatically (visible countdown, no keypresses required) or manually
(press SPACE per shot with --manual). Images are saved flat
into data/detr/{split}/images/ -- NO label files are written here; boxes
come later from Label Studio (see LABELING.md). A metadata.jsonl line per
capture records which class the frame was *intended* to show, as a
review aid only.

Keys:  q = quit    s = skip to next class    SPACE = capture (--manual,
OpenCV preview window must be focused)

Usage (from backend/ml/detr_gesture/, backend venv active):

    python collect_images.py --split train --per-class 60 --delay 2 \
      --session-id s01 --signer-id-alias dtb --lighting daylight \
      --background bedroom --camera-distance close --hand-used right \
      --clothing-note dark_hoodie
    python collect_images.py --split test --per-class 15 --manual \
      --session-id s02 --signer-id-alias dtb --lighting lamp \
      --background office --camera-distance far --hand-used left \
      --clothing-note light_shirt

This is a local tool. It is not part of the FastAPI app and must never
be imported by it.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import time
import uuid
from datetime import datetime, timezone
from typing import Dict, Optional

import cv2

from ml.detr_gesture.config import (
    DEFAULT_DATA_ROOT,
    NEGATIVE_CATEGORIES,
    load_classes,
    split_dirs,
)

WINDOW = "SIGNIFY detr sandbox -- collect (LOCAL)"
KEY_QUIT, KEY_SKIP = ord("q"), ord("s")

NEGATIVE_CATEGORY_PROMPTS = {
    "no_hand": "Show the empty scene: no hands, no signing, normal background.",
    "random_hand_movement": "Move hands naturally without forming any target sign.",
    "face_only": "Show face/upper body only with hands out of frame.",
    "object_in_hand": "Hold an everyday object without forming a sign.",
    "bad_lighting": "Use dim/backlit/uneven lighting with no signing.",
    "background_clutter": "Show a cluttered background with no signing gesture.",
    "open_palm_not_signing": "Show an open palm or casual wave-like hand, not a target sign.",
    "phone_in_hand": "Hold or use a phone without forming a sign.",
    "typing_keyboard": "Type naturally on a keyboard, no signing.",
    "hand_resting": "Rest hands on desk/lap/body, no signing.",
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="cv2 camera id")
    parser.add_argument(
        "--split",
        required=True,
        choices=("train", "test", "negative"),
        help="'negative' cycles hard-negative capture prompts (no hands/distractors) instead of gesture classes",
    )
    parser.add_argument("--per-class", type=int, default=60)
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="seconds to pause after each auto capture before the next countdown starts",
    )
    parser.add_argument(
        "--countdown",
        type=float,
        default=3.0,
        help="visible seconds before each auto capture",
    )
    parser.add_argument("--manual", action="store_true", help="capture on --capture-now-key instead of a timer")
    parser.add_argument(
        "--capture-now-key",
        default="space",
        help="manual capture key: 'space' or a single character. OpenCV preview window must be focused.",
    )
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="open the camera preview without saving images or metadata",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATA_ROOT, help="dataset root")
    parser.add_argument("--classes", type=Path, default=None, help="path to classes.json")
    parser.add_argument(
        "--session-id",
        default=None,
        help="recording session id, e.g. s01_daylight_bedroom",
    )
    parser.add_argument(
        "--signer-id-alias",
        default="unspecified",
        help="anonymous signer alias, never a real full name",
    )
    parser.add_argument(
        "--lighting",
        default="unspecified",
        help="lighting condition, e.g. daylight, lamp, low_light",
    )
    parser.add_argument(
        "--background",
        default="unspecified",
        help="background/location label, e.g. bedroom, office, cluttered_desk",
    )
    parser.add_argument(
        "--camera-distance",
        default="unspecified",
        help="camera distance, e.g. close, medium, far",
    )
    parser.add_argument(
        "--hand-used",
        default="unspecified",
        help="left, right, both, mixed, or none for no-hand negatives",
    )
    parser.add_argument(
        "--clothing-note",
        default="unspecified",
        help="brief clothing contrast note, e.g. dark_hoodie, light_shirt",
    )
    return parser


def parse_capture_key(value: str) -> int:
    normalized = value.strip().lower()
    if normalized == "space":
        return ord(" ")
    if len(value) == 1:
        return ord(value)
    raise argparse.ArgumentTypeError("--capture-now-key must be 'space' or one character")


def print_category_prompt(class_name: str, per_class: int, is_negative: bool) -> None:
    print("\n" + "=" * 72)
    if is_negative:
        print(f"negative category: {class_name}")
        print(f"show: {NEGATIVE_CATEGORY_PROMPTS.get(class_name, 'No target sign; capture a hard negative.')}")
    else:
        print(f"gesture class: {class_name}")
        print("show: the target gesture clearly inside the camera frame.")
    print(f"images to capture: {per_class}")
    print("=" * 72)


def build_metadata_row(args, filename: str, class_name: str, mode: str) -> dict:
    return {
        "schema_version": 2,
        "filename": filename,
        "class_hint": class_name,
        "split": args.split,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "camera_id": args.camera,
        "capture_mode": mode,
        "session_id": args.session_id,
        "signer_id_alias": args.signer_id_alias,
        "lighting": args.lighting,
        "background": args.background,
        "camera_distance": args.camera_distance,
        "hand_used": args.hand_used,
        "clothing_note": args.clothing_note,
    }


def imshow_or_die(frame) -> None:
    """cv2.imshow with an actionable error for the headless OpenCV build."""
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


def overlay(frame, lines) -> None:
    for i, (text, scale, color) in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (16, 34 + i * 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            2,
            cv2.LINE_AA,
        )


def run_preview_only(capture, args) -> int:
    print("preview-only mode: no images or metadata will be saved.")
    print("keys: q=quit")
    while True:
        ok, frame = capture.read()
        if not ok:
            print("camera read failed -- stopping.")
            return 1
        display = frame.copy()
        overlay(
            display,
            [
                ("PREVIEW ONLY -- no images saved", 1.0, (255, 255, 255)),
                (f"camera={args.camera} split={args.split}", 0.7, (200, 200, 200)),
                ("q quit", 0.6, (160, 160, 160)),
            ],
        )
        imshow_or_die(display)
        key = cv2.waitKey(1) & 0xFF
        if key == KEY_QUIT:
            return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        capture_key = parse_capture_key(args.capture_now_key)
    except argparse.ArgumentTypeError as exc:
        parser.error(str(exc))

    if args.session_id is None:
        args.session_id = datetime.now(timezone.utc).strftime("session_%Y%m%dT%H%M%SZ")

    # Negative captures cycle distractor categories, not gesture classes --
    # these images must contain NO gesture and never get label files.
    is_negative = args.split == "negative"
    classes = list(NEGATIVE_CATEGORIES) if is_negative else load_classes(args.classes)
    dirs = split_dirs(args.output_dir, args.split)
    dirs["images"].mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        print(f"could not open camera id {args.camera}")
        return 1

    if args.preview_only:
        try:
            return run_preview_only(capture, args)
        finally:
            capture.release()
            cv2.destroyAllWindows()

    mode = "manual" if args.manual else "auto"
    counts: Dict[str, int] = {name: 0 for name in classes}
    quitting = False

    def save_frame(frame, class_name: str) -> None:
        filename = f"{class_name}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}.jpg"
        cv2.imwrite(str(dirs["images"] / filename), frame)
        with open(dirs["metadata"], "a", encoding="utf-8") as fh:
            fh.write(json.dumps(build_metadata_row(args, filename, class_name, mode)) + "\n")
        counts[class_name] += 1
        print(f"saved [{class_name} {counts[class_name]}/{args.per_class}]: {filename}")

    print(f"collecting {args.per_class} x {len(classes)} classes into {dirs['images']}")
    print(
        "metadata: "
        f"session={args.session_id} signer={args.signer_id_alias} "
        f"lighting={args.lighting} background={args.background} "
        f"distance={args.camera_distance} hand={args.hand_used} clothing={args.clothing_note}"
    )
    print(
        "mode: "
        f"{'manual capture' if args.manual else f'auto capture (countdown={args.countdown:.1f}s, pause={args.delay:.1f}s)'}"
    )
    if args.manual:
        print(
            f"keys: q=quit  s=skip class  {args.capture_now_key}=capture "
            "(OpenCV preview window must be focused)"
        )
    else:
        print("keys: q=quit  s=skip class  (no capture key needed in auto mode)")

    for class_name in classes:
        if quitting:
            break
        print_category_prompt(class_name, args.per_class, is_negative)
        next_capture_at = time.time() + args.countdown

        while counts[class_name] < args.per_class:
            ok, frame = capture.read()
            if not ok:
                print("camera read failed -- stopping.")
                quitting = True
                break
            clean = frame  # keep the saved frame free of overlay text
            display = frame.copy()

            now = time.time()
            lines = [
                (
                    f"{'NEGATIVE — do not sign.' if is_negative else 'SIGN'}: {class_name}",
                    1.1,
                    (255, 255, 255),
                ),
                (f"captured {counts[class_name]}/{args.per_class}  [{mode}]", 0.7, (200, 200, 200)),
                (
                    "q quit | s skip class"
                    + (f" | {args.capture_now_key} capture" if args.manual else ""),
                    0.6,
                    (160, 160, 160),
                ),
            ]
            if not args.manual:
                wait_left = max(0.0, next_capture_at - now)
                lines.append((f"CAPTURE IN {wait_left:.1f}s", 0.9, (0, 255, 0)))
            overlay(display, lines)
            imshow_or_die(display)

            key = cv2.waitKey(1) & 0xFF
            if key == KEY_QUIT:
                quitting = True
                break
            if key == KEY_SKIP:
                print(f"skipped {class_name} at {counts[class_name]} captures")
                break
            if args.manual:
                if key == capture_key:
                    save_frame(clean, class_name)
            elif now >= next_capture_at:
                save_frame(clean, class_name)
                next_capture_at = time.time() + args.delay + args.countdown
        print(f"category complete: {class_name} -> {counts[class_name]} images")

    capture.release()
    cv2.destroyAllWindows()

    total_images = sum(counts.values())
    print(f"\nsession capture counts (split={args.split}):")
    for name in classes:
        print(f"  {name:>12}: {counts[name]}")
    print(f"\ntotal images captured this run: {total_images}")
    print(f"\nimages: {dirs['images']}")
    print(f"metadata: {dirs['metadata']}")
    print(f"validation command: python validate_dataset.py --split {args.split}")
    print("review and DELETE bad/blurry shots before labeling -- see README.md.")
    if is_negative:
        print("negative split is images-only: do NOT create labels; metadata class_hint drives FP breakdown.")
    else:
        print("metadata class_hint is a review aid only; real labels come from Label Studio.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
