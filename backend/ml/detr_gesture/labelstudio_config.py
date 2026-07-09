# Part of the SignDETR-inspired DETR gesture sandbox (see
# THIRD_PARTY_NOTICES.md at the repo root). Original helper for this
# project -- SignDETR has no direct equivalent.
"""Label Studio helpers: emit the labeling config XML, and verify an
exported "YOLO with images" folder before it's copied into a split.

Class ORDER is the whole point of this file: YOLO label files store the
class index, and Label Studio derives that index from the order labels
appear in the labeling config. Generating the XML from classes.json (and
checking classes.txt on the way back out) closes the loop in both
directions.

Usage (from backend/ml/detr_gesture/, backend venv active):

    python labelstudio_config.py                     # print XML to paste into Label Studio
    python labelstudio_config.py --check-export DIR  # verify an unzipped YOLO export
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
from typing import List

from ml.detr_gesture.config import load_classes

# Stable, high-contrast palette; cycles if there are ever more classes.
LABEL_COLORS = ("#3B82F6", "#A855F7", "#22C55E", "#EAB308", "#FB7185", "#7CC4D8")


def build_label_config_xml(classes: List[str]) -> str:
    lines = [
        "<View>",
        '  <Image name="image" value="$image" zoom="true"/>',
        '  <RectangleLabels name="label" toName="image">',
    ]
    for index, name in enumerate(classes):
        color = LABEL_COLORS[index % len(LABEL_COLORS)]
        lines.append(f'    <Label value="{name}" background="{color}"/>')
    lines.extend(["  </RectangleLabels>", "</View>"])
    return "\n".join(lines)


def check_export(export_dir: Path, classes: List[str]) -> List[str]:
    """Return a list of problems with an unzipped YOLO export (empty = OK)."""
    problems: List[str] = []
    images_dir = export_dir / "images"
    labels_dir = export_dir / "labels"
    classes_txt = export_dir / "classes.txt"

    if not images_dir.is_dir():
        problems.append(f"missing {images_dir} (did you pick 'YOLO with images'?)")
    if not labels_dir.is_dir():
        problems.append(f"missing {labels_dir}")
    if not classes_txt.is_file():
        problems.append(f"missing {classes_txt}")
    else:
        exported = [
            line.strip()
            for line in classes_txt.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if exported != classes:
            problems.append(
                "classes.txt order does NOT match classes.json -- retraining on this "
                f"export would silently swap classes.\n    exported: {exported}\n"
                f"    expected: {classes}"
            )

    if images_dir.is_dir() and labels_dir.is_dir():
        image_stems = {p.stem for p in images_dir.iterdir() if p.is_file()}
        label_stems = {p.stem for p in labels_dir.glob("*.txt")}
        unlabeled = sorted(image_stems - label_stems)
        if unlabeled:
            problems.append(f"{len(unlabeled)} exported images have no label file (first: {unlabeled[:5]})")

    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--classes", type=Path, default=None, help="path to classes.json")
    parser.add_argument(
        "--check-export",
        type=Path,
        default=None,
        metavar="DIR",
        help="verify an unzipped 'YOLO with images' export instead of printing XML",
    )
    args = parser.parse_args()

    classes = load_classes(args.classes)

    if args.check_export is None:
        print(build_label_config_xml(classes))
        return 0

    problems = check_export(args.check_export, classes)
    if problems:
        print(f"export check FAILED for {args.check_export}:")
        for problem in problems:
            print(f"  [ERROR] {problem}")
        return 1
    print(f"export check OK for {args.check_export} ({len(classes)} classes, order verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
