# Part of the SignDETR-inspired DETR gesture sandbox (see
# THIRD_PARTY_NOTICES.md at the repo root). Original helper for this
# project -- SignDETR has no direct equivalent.
"""Validate a YOLO-format split before labeling review or training.

Checks:
  - images/ and labels/ folders exist and are not empty
  - every image has a label file, every label file has an image
  - every label line parses (5 fields, class id in range, bbox in bounds)
  - duplicate image stems (foo.jpg + foo.png would fight over foo.txt)
  - optional classes.txt (from Label Studio's YOLO export) matches
    classes.json exactly, order included
  - per-class box counts

Usage (from backend/ml/detr_gesture/, backend venv active):

    python validate_dataset.py --split train
    python validate_dataset.py --split test
    python validate_dataset.py --split negative

Exit code is non-zero when errors are found, so train.py can gate on it.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List

from ml.detr_gesture.config import (
    DEFAULT_DATA_ROOT,
    MIN_IMAGES_PER_SHIPPABLE_CLASS,
    MIN_NEGATIVE_IMAGES_PER_CATEGORY,
    NEGATIVE_CATEGORIES,
    REQUIRED_CAPTURE_METADATA_FIELDS,
    SHIPPABLE_GESTURES,
    load_classes,
    split_dirs,
)
from ml.detr_gesture.dataset import (
    label_path_for,
    list_image_files,
    parse_yolo_label_line,
)

# Cap per-category detail lines so a fully unlabeled split of 500 images
# doesn't print 500 errors.
MAX_DETAIL_LINES = 20
UNSPECIFIED_METADATA_VALUES = {"", "unknown", "unspecified", "n/a", "na"}


@dataclass
class ValidationReport:
    split: str
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    image_count: int = 0
    label_file_count: int = 0
    per_class_images: Dict[str, int] = field(default_factory=dict)
    per_class_boxes: Dict[str, int] = field(default_factory=dict)
    per_session_counts: Dict[str, int] = field(default_factory=dict)
    negative_category_counts: Dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors


def _metadata_value_missing(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() in UNSPECIFIED_METADATA_VALUES
    return False


def _load_metadata_by_filename(metadata_path: Path, report: ValidationReport) -> Dict[str, dict]:
    metadata_by_filename: Dict[str, dict] = {}
    if not metadata_path.exists():
        if report.image_count:
            report.warnings.append(
                f"metadata missing: {metadata_path} -- dataset diversity cannot be verified"
            )
        return metadata_by_filename

    with open(metadata_path, "r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                report.warnings.append(f"{metadata_path.name}:{line_no}: invalid JSON ({exc})")
                continue
            filename = row.get("filename")
            if isinstance(filename, str) and filename:
                metadata_by_filename[filename] = row
            else:
                report.warnings.append(f"{metadata_path.name}:{line_no}: missing filename")
    return metadata_by_filename


def _add_metadata_warnings_and_session_summary(
    report: ValidationReport,
    images: List[Path],
    metadata_by_filename: Dict[str, dict],
) -> None:
    missing_row_count = 0
    missing_field_counts: Counter = Counter()
    per_session: Counter = Counter()

    for image in images:
        row = metadata_by_filename.get(image.name)
        if row is None:
            missing_row_count += 1
            per_session["unknown"] += 1
            for field_name in REQUIRED_CAPTURE_METADATA_FIELDS:
                missing_field_counts[field_name] += 1
            continue

        session_id = row.get("session_id")
        if _metadata_value_missing(session_id):
            per_session["unknown"] += 1
        else:
            per_session[str(session_id)] += 1
        for field_name in REQUIRED_CAPTURE_METADATA_FIELDS:
            if _metadata_value_missing(row.get(field_name)):
                missing_field_counts[field_name] += 1

    report.per_session_counts = dict(sorted(per_session.items()))
    if missing_row_count:
        report.warnings.append(f"{missing_row_count} images have no metadata row")
    for field_name in REQUIRED_CAPTURE_METADATA_FIELDS:
        count = missing_field_counts.get(field_name, 0)
        if count:
            report.warnings.append(
                f"metadata field {field_name!r} missing/unspecified for {count}/{len(images)} images"
            )

    real_sessions = [name for name in per_session if name != "unknown"]
    if images and len(real_sessions) < 3:
        if not real_sessions:
            report.warnings.append(
                "no usable recording sessions found -- target at least 3 sessions before shipping DETR"
            )
        else:
            report.warnings.append(
                f"only {len(real_sessions)} recording session(s) found -- "
                "target at least 3 sessions before shipping DETR"
            )


def _infer_class_hint(image: Path, classes: List[str], metadata_by_filename: Dict[str, dict]) -> str:
    row = metadata_by_filename.get(image.name)
    if row is not None:
        class_hint = row.get("class_hint")
        if isinstance(class_hint, str) and class_hint:
            return class_hint
    for class_name in sorted(classes, key=len, reverse=True):
        if image.name.startswith(f"{class_name}_"):
            return class_name
    return "unknown"


def _warn_if_negative_split_missing(report: ValidationReport, data_root: Path) -> None:
    negative_images_dir = split_dirs(data_root, "negative")["images"]
    if not negative_images_dir.is_dir() or not list_image_files(negative_images_dir):
        report.warnings.append(
            "missing negative split or it has no images -- DETR false-positive readiness cannot pass"
        )


def _warn_on_low_class_support(report: ValidationReport, split: str) -> None:
    minimum = MIN_IMAGES_PER_SHIPPABLE_CLASS.get(split)
    if minimum is None:
        return
    for class_name in SHIPPABLE_GESTURES:
        count = report.per_class_images.get(class_name, 0)
        if count < minimum:
            report.warnings.append(
                f"low image support for shippable class {class_name!r}: "
                f"{count}/{minimum} {split} images"
            )


def validate_negative_split(data_root: Path) -> ValidationReport:
    """Images-only check: the negative split has no labels by definition."""
    report = ValidationReport(split="negative")
    dirs = split_dirs(data_root, "negative")
    images_dir = dirs["images"]
    if not images_dir.is_dir():
        report.errors.append(f"missing images folder: {images_dir}")
        return report
    images = list_image_files(images_dir)
    report.image_count = len(images)
    if not images:
        report.errors.append(f"images folder is empty: {images_dir}")

    metadata_by_filename = _load_metadata_by_filename(dirs["metadata"], report)
    _add_metadata_warnings_and_session_summary(report, images, metadata_by_filename)

    if dirs["labels"].is_dir():
        label_artifacts = sorted(p for p in dirs["labels"].iterdir() if p.is_file())
    else:
        label_artifacts = []
    report.label_file_count = len(label_artifacts)
    if label_artifacts:
        report.errors.append(
            f"negative split must not have labels, but {dirs['labels']} contains files "
            "-- negatives contain zero gestures by definition"
        )

    category_counts = {name: 0 for name in NEGATIVE_CATEGORIES}
    unknown_count = 0
    for image in images:
        category = _infer_class_hint(image, list(NEGATIVE_CATEGORIES), metadata_by_filename)
        if category in category_counts:
            category_counts[category] += 1
        else:
            unknown_count += 1
    if unknown_count:
        category_counts["unknown"] = unknown_count
    report.negative_category_counts = category_counts
    for category, count in category_counts.items():
        if category == "unknown":
            continue
        if count < MIN_NEGATIVE_IMAGES_PER_CATEGORY:
            report.warnings.append(
                f"low negative support for {category!r}: "
                f"{count}/{MIN_NEGATIVE_IMAGES_PER_CATEGORY} images"
            )
    return report


def validate_split(split: str, data_root: Path, classes: List[str]) -> ValidationReport:
    if split == "negative":
        return validate_negative_split(data_root)
    report = ValidationReport(split=split)
    dirs = split_dirs(data_root, split)
    images_dir, labels_dir = dirs["images"], dirs["labels"]
    num_classes = len(classes)

    if not images_dir.is_dir():
        report.errors.append(f"missing images folder: {images_dir}")
        return report
    images = list_image_files(images_dir)
    report.image_count = len(images)
    if not images:
        report.errors.append(f"images folder is empty: {images_dir}")

    metadata_by_filename = _load_metadata_by_filename(dirs["metadata"], report)
    _add_metadata_warnings_and_session_summary(report, images, metadata_by_filename)
    class_image_counter: Counter = Counter(
        _infer_class_hint(image, classes, metadata_by_filename) for image in images
    )
    report.per_class_images = {name: class_image_counter.get(name, 0) for name in classes}
    if class_image_counter.get("unknown", 0):
        report.per_class_images["unknown"] = class_image_counter["unknown"]
    _warn_on_low_class_support(report, split)
    _warn_if_negative_split_missing(report, data_root)

    stem_counts = Counter(p.stem for p in images)
    for stem, count in sorted(stem_counts.items()):
        if count > 1:
            report.errors.append(
                f"duplicate image stem {stem!r} ({count} files) -- "
                f"both would map to labels/{stem}.txt"
            )

    if not labels_dir.is_dir():
        report.errors.append(
            f"missing labels folder: {labels_dir} "
            "(export from Label Studio first -- see LABELING.md)"
        )
        return report
    label_files = sorted(labels_dir.glob("*.txt"))
    report.label_file_count = len(label_files)
    if not label_files:
        report.errors.append(f"labels folder is empty: {labels_dir}")

    missing_labels = [p.name for p in images if not label_path_for(p, labels_dir).exists()]
    for name in missing_labels[:MAX_DETAIL_LINES]:
        report.errors.append(f"image has no label file: {name}")
    if len(missing_labels) > MAX_DETAIL_LINES:
        report.errors.append(f"...and {len(missing_labels) - MAX_DETAIL_LINES} more images without labels")

    image_stems = {p.stem for p in images}
    orphans = [p.name for p in label_files if p.stem not in image_stems]
    for name in orphans[:MAX_DETAIL_LINES]:
        report.warnings.append(f"label file has no matching image: {name}")
    if len(orphans) > MAX_DETAIL_LINES:
        report.warnings.append(f"...and {len(orphans) - MAX_DETAIL_LINES} more orphan label files")

    box_counter: Counter = Counter()
    parse_error_count = 0
    for label_file in label_files:
        with open(label_file, "r", encoding="utf-8") as fh:
            lines = fh.readlines()
        boxes_in_file = 0
        for line_no, line in enumerate(lines, start=1):
            try:
                parsed = parse_yolo_label_line(line, num_classes)
            except ValueError as exc:
                parse_error_count += 1
                if parse_error_count <= MAX_DETAIL_LINES:
                    report.errors.append(f"{label_file.name}:{line_no}: {exc}")
                continue
            if parsed is not None:
                boxes_in_file += 1
                box_counter[classes[parsed[0]]] += 1
        if not boxes_in_file and label_file.stem in image_stems:
            report.warnings.append(
                f"{label_file.name}: no boxes (background-only image) -- fine if intentional"
            )
    if parse_error_count > MAX_DETAIL_LINES:
        report.errors.append(f"...and {parse_error_count - MAX_DETAIL_LINES} more label parse errors")

    report.per_class_boxes = {name: box_counter.get(name, 0) for name in classes}
    for name, count in report.per_class_boxes.items():
        if count == 0:
            report.warnings.append(f"class {name!r} has zero labeled boxes in this split")

    classes_txt = dirs["classes_txt"]
    if classes_txt.exists():
        exported = [line.strip() for line in classes_txt.read_text(encoding="utf-8").splitlines() if line.strip()]
        if exported != classes:
            report.errors.append(
                f"classes.txt does not match classes.json (order matters!): "
                f"exported={exported} expected={classes}"
            )
    else:
        report.warnings.append(
            f"no classes.txt found at {classes_txt} -- copy it from the Label Studio "
            "export so class order can be verified"
        )

    return report


def print_report(report: ValidationReport) -> None:
    print(f"\n=== validate_dataset: split={report.split} ===")
    print(f"images: {report.image_count}   label files: {report.label_file_count}")
    if report.split == "negative":
        print("negative categories:")
        for name, count in report.negative_category_counts.items():
            print(f"  {name:>24}: {count}")
    else:
        print("images per class:")
        for name, count in report.per_class_images.items():
            print(f"  {name:>12}: {count}")
        print("boxes per class:")
        for name, count in report.per_class_boxes.items():
            print(f"  {name:>12}: {count}")
    if report.per_session_counts:
        print("images per session:")
        for name, count in report.per_session_counts.items():
            print(f"  {name:>24}: {count}")
    if report.warnings:
        print(f"\nwarnings ({len(report.warnings)}):")
        for line in report.warnings:
            print(f"  [warn] {line}")
    if report.errors:
        print(f"\nerrors ({len(report.errors)}):")
        for line in report.errors:
            print(f"  [ERROR] {line}")
        print("\nRESULT: FAILED")
    else:
        print("\nRESULT: OK")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=("train", "test", "negative"))
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--classes", type=Path, default=None, help="path to classes.json")
    args = parser.parse_args()

    classes = load_classes(args.classes)
    report = validate_split(args.split, args.data_root, classes)
    print_report(report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
