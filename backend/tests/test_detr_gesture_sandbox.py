"""Tests for the DETR gesture sandbox (backend/ml/detr_gesture/).

The sandbox is not part of the production app, but its pieces that are
cheap to test deterministically -- label parsing, dataset shapes, the
validator's error taxonomy, Hungarian matching, loss wiring, and model
output contracts -- are tested here so a refactor can't silently break
the training workflow. Nothing here touches a camera, Label Studio, or
pretrained-weight downloads (the model is built with weights=None).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from ml.detr_gesture.config import (
    CLASSES_PATH,
    NEGATIVE_CATEGORIES,
    LossWeights,
    ModelConfig,
    load_classes,
)
from ml.detr_gesture.collect_images import (
    build_arg_parser,
    build_metadata_row,
    parse_capture_key,
)
from ml.detr_gesture.dataset import (
    DetrGestureDataset,
    collate_fn,
    parse_yolo_label_line,
)
from ml.detr_gesture.generate_proxy_negatives import (
    PROXY_LIMITATION,
    PROXY_SOURCE,
    generate_proxy_dataset,
)
from ml.detr_gesture.labelstudio_config import build_label_config_xml, check_export
from ml.detr_gesture.loss import HungarianMatcher, SetCriterion, box_cxcywh_to_xyxy
from ml.detr_gesture.model import DetrGestureNet, decode_predictions
from ml.detr_gesture.validate_dataset import validate_split

EXPECTED_CLASSES = ["hello", "thank_you", "i_love_you", "stop", "good", "okay"]


def make_image(path: Path, size: int = 32) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (size, size), color=(120, 60, 200)).save(path)


def make_split(root: Path, split: str, entries, classes_txt=None) -> None:
    """entries: list of (stem, label_text_or_None)."""
    images = root / split / "images"
    labels = root / split / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    for stem, label_text in entries:
        make_image(images / f"{stem}.jpg")
        if label_text is not None:
            (labels / f"{stem}.txt").write_text(label_text, encoding="utf-8")
    if classes_txt is not None:
        (root / split / "classes.txt").write_text("\n".join(classes_txt) + "\n", encoding="utf-8")


def metadata_row(filename: str, class_hint: str, session_id: str = "s01") -> dict:
    return {
        "schema_version": 2,
        "filename": filename,
        "class_hint": class_hint,
        "split": "train",
        "timestamp_utc": "2026-01-01T00:00:00+00:00",
        "camera_id": 0,
        "capture_mode": "manual",
        "session_id": session_id,
        "signer_id_alias": "tester",
        "lighting": "daylight",
        "background": "office",
        "camera_distance": "close",
        "hand_used": "right",
        "clothing_note": "dark_shirt",
    }


def write_metadata(root: Path, split: str, rows) -> None:
    metadata = root / split / "metadata.jsonl"
    metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )


# ── collector CLI/metadata helpers ───────────────────────────────────────


def test_collect_images_cli_defaults_support_auto_countdown_and_preview():
    parser = build_arg_parser()
    args = parser.parse_args(["--split", "negative"])

    assert args.split == "negative"
    assert args.manual is False
    assert args.countdown == pytest.approx(3.0)
    assert args.delay == pytest.approx(2.0)
    assert args.capture_now_key == "space"
    assert args.preview_only is False

    preview_args = parser.parse_args(["--split", "negative", "--preview-only"])
    assert preview_args.preview_only is True


def test_collect_images_capture_key_parser():
    assert parse_capture_key("space") == ord(" ")
    assert parse_capture_key("c") == ord("c")
    with pytest.raises(Exception, match="space"):
        parse_capture_key("enter")


def test_collect_images_metadata_row_preserves_negative_class_hint():
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--split",
            "negative",
            "--session-id",
            "n01",
            "--signer-id-alias",
            "dtb",
            "--lighting",
            "daylight",
            "--background",
            "clean_wall",
            "--camera-distance",
            "close",
            "--hand-used",
            "mixed",
            "--clothing-note",
            "dark_shirt",
        ]
    )

    row = build_metadata_row(args, "no_hand_123.jpg", "no_hand", "auto")

    assert row["schema_version"] == 2
    assert row["filename"] == "no_hand_123.jpg"
    assert row["class_hint"] == "no_hand"
    assert row["split"] == "negative"
    assert row["capture_mode"] == "auto"
    assert row["session_id"] == "n01"
    assert row["signer_id_alias"] == "dtb"
    assert row["lighting"] == "daylight"
    assert row["background"] == "clean_wall"
    assert row["camera_distance"] == "close"
    assert row["hand_used"] == "mixed"
    assert row["clothing_note"] == "dark_shirt"


def test_generate_proxy_negatives_writes_metadata_and_no_labels(tmp_path):
    counts = generate_proxy_dataset(tmp_path, per_category=2, seed=123)

    assert counts == {category: 2 for category in NEGATIVE_CATEGORIES}
    images = sorted((tmp_path / "negative/images").glob("*.jpg"))
    assert len(images) == len(NEGATIVE_CATEGORIES) * 2
    assert not (tmp_path / "negative/labels").exists()

    rows = [
        json.loads(line)
        for line in (tmp_path / "negative/metadata.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == len(images)
    first = rows[0]
    assert first["split"] == "negative"
    assert first["source"] == PROXY_SOURCE
    assert first["generated"] is True
    assert first["limitation"] == PROXY_LIMITATION
    assert first["class_hint"] in NEGATIVE_CATEGORIES
    assert first["filename"].endswith(".jpg")

    report = validate_split("negative", tmp_path, EXPECTED_CLASSES)
    assert report.ok, report.errors
    assert report.label_file_count == 0


def test_generate_proxy_negatives_refuses_existing_negative_labels(tmp_path):
    labels = tmp_path / "negative/labels"
    labels.mkdir(parents=True)
    (labels / "accidental.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="label-free"):
        generate_proxy_dataset(tmp_path, per_category=1)


# ── classes.json contract ────────────────────────────────────────────────


def test_classes_json_has_the_six_v1_classes_in_order():
    assert load_classes(CLASSES_PATH) == EXPECTED_CLASSES


def test_load_classes_rejects_duplicates_and_empties(tmp_path):
    bad_dup = tmp_path / "dup.json"
    bad_dup.write_text(json.dumps({"classes": ["hello", "hello"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        load_classes(bad_dup)

    bad_empty = tmp_path / "empty.json"
    bad_empty.write_text(json.dumps({"classes": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty"):
        load_classes(bad_empty)


# ── YOLO label parsing ───────────────────────────────────────────────────


def test_parse_yolo_label_line_valid_and_blank():
    assert parse_yolo_label_line("2 0.5 0.5 0.25 0.3", num_classes=6) == (2, 0.5, 0.5, 0.25, 0.3)
    assert parse_yolo_label_line("   \n", num_classes=6) is None


@pytest.mark.parametrize(
    "line, reason",
    [
        ("1 0.5 0.5 0.25", "expected 5 fields"),
        ("x 0.5 0.5 0.2 0.2", "not an integer"),
        ("9 0.5 0.5 0.2 0.2", "out of range"),
        ("1 1.5 0.5 0.2 0.2", "outside"),
        ("1 0.5 0.5 0 0.2", "width/height"),
    ],
)
def test_parse_yolo_label_line_rejects(line, reason):
    with pytest.raises(ValueError, match=reason):
        parse_yolo_label_line(line, num_classes=6)


# ── dataset ──────────────────────────────────────────────────────────────


def test_dataset_shapes_and_collate(tmp_path):
    make_split(
        tmp_path,
        "train",
        [
            ("a", "0 0.5 0.5 0.25 0.25\n1 0.25 0.25 0.1 0.1\n"),
            ("b", "2 0.6 0.6 0.2 0.2\n"),
        ],
    )
    ds = DetrGestureDataset(tmp_path / "train/images", tmp_path / "train/labels", num_classes=6)
    assert len(ds) == 2

    image, target = ds[0]
    assert image.shape == (3, 224, 224)
    assert image.dtype == torch.float32
    assert target["labels"].tolist() == [0, 1]
    assert target["boxes"].shape == (2, 4)

    images, targets = collate_fn([ds[0], ds[1]])
    assert images.shape == (2, 3, 224, 224)
    assert len(targets) == 2


def test_dataset_missing_label_file_is_background(tmp_path):
    make_split(tmp_path, "train", [("lonely", None)])
    ds = DetrGestureDataset(tmp_path / "train/images", tmp_path / "train/labels", num_classes=6)
    _, target = ds[0]
    assert target["labels"].shape == (0,)
    assert target["boxes"].shape == (0, 4)


# ── validator ────────────────────────────────────────────────────────────


def test_validate_split_passes_clean_data_and_counts_classes(tmp_path):
    make_split(
        tmp_path,
        "train",
        [
            ("a", "0 0.5 0.5 0.2 0.2\n"),
            ("b", "0 0.5 0.5 0.2 0.2\n3 0.4 0.4 0.1 0.1\n"),
        ],
        classes_txt=EXPECTED_CLASSES,
    )
    report = validate_split("train", tmp_path, EXPECTED_CLASSES)
    assert report.ok, report.errors
    assert report.per_class_boxes["hello"] == 2
    assert report.per_class_boxes["stop"] == 1
    assert report.per_class_boxes["okay"] == 0


def test_validate_split_flags_the_error_taxonomy(tmp_path):
    make_split(
        tmp_path,
        "train",
        [
            ("no_label", None),                          # image without label
            ("bad_class", "42 0.5 0.5 0.2 0.2\n"),       # class id out of range
            ("bad_box", "0 0.5 0.5 2.0 0.2\n"),          # bbox out of bounds
        ],
        classes_txt=list(reversed(EXPECTED_CLASSES)),    # order mismatch
    )
    (tmp_path / "train/labels/orphan.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    make_image(tmp_path / "train/images/dupe.jpg")
    make_image(tmp_path / "train/images/dupe.png")       # duplicate stem
    (tmp_path / "train/labels/dupe.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    report = validate_split("train", tmp_path, EXPECTED_CLASSES)
    assert not report.ok
    joined_errors = "\n".join(report.errors)
    assert "no_label.jpg" in joined_errors
    assert "out of range" in joined_errors
    assert "bad_box" in joined_errors
    assert "classes.txt does not match" in joined_errors
    assert "duplicate image stem" in joined_errors
    assert any("orphan" in w for w in report.warnings)


def test_validate_split_missing_folders(tmp_path):
    report = validate_split("train", tmp_path, EXPECTED_CLASSES)
    assert not report.ok
    assert any("missing images folder" in e for e in report.errors)


def test_validate_split_reports_metadata_class_and_session_summaries(tmp_path):
    make_split(
        tmp_path,
        "train",
        [
            ("hello_a", "0 0.5 0.5 0.2 0.2\n"),
            ("thank_you_a", "1 0.5 0.5 0.2 0.2\n"),
            ("i_love_you_a", "2 0.5 0.5 0.2 0.2\n"),
        ],
        classes_txt=EXPECTED_CLASSES,
    )
    write_metadata(
        tmp_path,
        "train",
        [
            metadata_row("hello_a.jpg", "hello", "s01"),
            metadata_row("thank_you_a.jpg", "thank_you", "s02"),
            metadata_row("i_love_you_a.jpg", "i_love_you", "s02"),
        ],
    )

    report = validate_split("train", tmp_path, EXPECTED_CLASSES)

    assert report.ok, report.errors
    assert report.per_class_images["hello"] == 1
    assert report.per_class_images["thank_you"] == 1
    assert report.per_class_images["i_love_you"] == 1
    assert report.per_session_counts == {"s01": 1, "s02": 2}
    assert not any("missing/unspecified" in warning for warning in report.warnings)


def test_validate_split_warns_on_narrow_real_world_dataset(tmp_path):
    make_split(
        tmp_path,
        "train",
        [("hello_a", "0 0.5 0.5 0.2 0.2\n")],
        classes_txt=EXPECTED_CLASSES,
    )
    write_metadata(
        tmp_path,
        "train",
        [
            {
                **metadata_row("hello_a.jpg", "hello", "s01"),
                "lighting": "unspecified",
                "background": "",
            }
        ],
    )

    report = validate_split("train", tmp_path, EXPECTED_CLASSES)

    joined_warnings = "\n".join(report.warnings)
    assert "only 1 recording session(s)" in joined_warnings
    assert "missing negative split" in joined_warnings
    assert "low image support for shippable class 'hello': 1/60" in joined_warnings
    assert "low image support for shippable class 'thank_you': 0/60" in joined_warnings
    assert "metadata field 'lighting' missing/unspecified" in joined_warnings
    assert "metadata field 'background' missing/unspecified" in joined_warnings


def test_negative_categories_match_required_capture_list():
    assert list(NEGATIVE_CATEGORIES) == [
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
    ]


def test_validate_negative_split_passes_images_only_and_counts_categories(tmp_path):
    images = tmp_path / "negative/images"
    make_image(images / "no_hand_a.jpg")
    make_image(images / "face_only_a.jpg")
    make_image(images / "missing_metadata.jpg")
    write_metadata(
        tmp_path,
        "negative",
        [
            {**metadata_row("no_hand_a.jpg", "no_hand", "s01"), "split": "negative", "hand_used": "none"},
            {**metadata_row("face_only_a.jpg", "face_only", "s02"), "split": "negative", "hand_used": "none"},
        ],
    )

    report = validate_split("negative", tmp_path, EXPECTED_CLASSES)

    assert report.ok, report.errors
    assert report.image_count == 3
    assert report.label_file_count == 0
    assert report.negative_category_counts["no_hand"] == 1
    assert report.negative_category_counts["face_only"] == 1
    assert report.negative_category_counts["unknown"] == 1
    assert report.per_session_counts == {"s01": 1, "s02": 1, "unknown": 1}
    assert any("images have no metadata row" in warning for warning in report.warnings)
    assert any("low negative support for 'no_hand': 1/20" in warning for warning in report.warnings)


def test_validate_negative_split_fails_empty_images_folder(tmp_path):
    (tmp_path / "negative/images").mkdir(parents=True)

    report = validate_split("negative", tmp_path, EXPECTED_CLASSES)

    assert not report.ok
    assert any("images folder is empty" in error for error in report.errors)


def test_validate_negative_split_fails_if_labels_exist(tmp_path):
    make_image(tmp_path / "negative/images/no_hand_a.jpg")
    labels = tmp_path / "negative/labels"
    labels.mkdir(parents=True)
    (labels / "leaked_label.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    report = validate_split("negative", tmp_path, EXPECTED_CLASSES)

    assert not report.ok
    assert any("must not have labels" in error for error in report.errors)


# ── matching + loss ──────────────────────────────────────────────────────


def test_hungarian_matcher_picks_the_obvious_query():
    num_classes = 2
    logits = torch.full((1, 3, num_classes + 1), -5.0)
    logits[0, 0, 0] = 5.0   # query 0: confident class 0
    logits[0, 1, 1] = 5.0   # query 1: confident class 1  <- should match
    logits[0, 2, 2] = 5.0   # query 2: confident no-object
    boxes = torch.tensor([[[0.1, 0.1, 0.05, 0.05],
                           [0.5, 0.5, 0.2, 0.2],      # query 1: exact target box
                           [0.9, 0.9, 0.05, 0.05]]])
    targets = [{"labels": torch.tensor([1]), "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2]])}]

    matcher = HungarianMatcher(LossWeights())
    indices = matcher({"pred_logits": logits, "pred_boxes": boxes}, targets)
    query_idx, target_idx = indices[0]
    assert query_idx.tolist() == [1]
    assert target_idx.tolist() == [0]


def test_criterion_losses_finite_and_differentiable():
    torch.manual_seed(0)
    num_classes = 6
    logits = torch.randn(2, 4, num_classes + 1, requires_grad=True)
    boxes = torch.cat(
        [torch.rand(2, 4, 2) * 0.4 + 0.3, torch.rand(2, 4, 2) * 0.2 + 0.1], dim=-1
    ).detach().requires_grad_(True)
    targets = [
        {"labels": torch.tensor([0, 3]), "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.2], [0.3, 0.6, 0.15, 0.25]])},
        {"labels": torch.zeros((0,), dtype=torch.int64), "boxes": torch.zeros((0, 4))},  # background image
    ]

    criterion = SetCriterion(num_classes, LossWeights())
    losses = criterion({"pred_logits": logits, "pred_boxes": boxes}, targets)
    assert set(losses) == {"loss_ce", "loss_bbox", "loss_giou", "loss_total"}
    for name, value in losses.items():
        assert torch.isfinite(value), f"{name} is not finite"
    losses["loss_total"].backward()
    assert logits.grad is not None
    assert boxes.grad is not None


def test_criterion_all_background_batch():
    num_classes = 6
    logits = torch.randn(1, 4, num_classes + 1, requires_grad=True)
    boxes = torch.rand(1, 4, 4) * 0.3 + 0.2
    targets = [{"labels": torch.zeros((0,), dtype=torch.int64), "boxes": torch.zeros((0, 4))}]
    losses = SetCriterion(num_classes, LossWeights())({"pred_logits": logits, "pred_boxes": boxes}, targets)
    assert float(losses["loss_bbox"]) == 0.0
    assert float(losses["loss_giou"]) == 0.0
    losses["loss_total"].backward()  # CE over no-object still trains


def test_box_conversion_roundtrip_values():
    xyxy = box_cxcywh_to_xyxy(torch.tensor([0.5, 0.5, 0.2, 0.4]))
    assert torch.allclose(xyxy, torch.tensor([0.4, 0.3, 0.6, 0.7]))


# ── model contract ───────────────────────────────────────────────────────


def test_model_forward_shapes_and_decode():
    cfg = ModelConfig(num_classes=6, num_queries=5)
    model = DetrGestureNet(cfg, pretrained_backbone=False).eval()
    with torch.no_grad():
        outputs = model(torch.randn(2, 3, 224, 224))

    assert outputs["pred_logits"].shape == (2, 5, 7)
    assert outputs["pred_boxes"].shape == (2, 5, 4)
    assert float(outputs["pred_boxes"].min()) > 0.0
    assert float(outputs["pred_boxes"].max()) < 1.0

    everything = decode_predictions(outputs, confidence_threshold=0.0)
    assert [len(dets) for dets in everything] == [5, 5]
    scores = [d["score"] for d in everything[0]]
    assert scores == sorted(scores, reverse=True)
    assert decode_predictions(outputs, confidence_threshold=1.01) == [[], []]


# ── Label Studio helpers ─────────────────────────────────────────────────


def test_labelstudio_xml_preserves_class_order():
    xml = build_label_config_xml(EXPECTED_CLASSES)
    positions = [xml.index(f'value="{name}"') for name in EXPECTED_CLASSES]
    assert positions == sorted(positions)
    assert xml.count("<Label ") == len(EXPECTED_CLASSES)


def test_check_export_flags_order_mismatch_and_missing_labels(tmp_path):
    export = tmp_path / "export"
    (export / "images").mkdir(parents=True)
    (export / "labels").mkdir()
    make_image(export / "images/x.jpg")
    (export / "classes.txt").write_text("\n".join(reversed(EXPECTED_CLASSES)), encoding="utf-8")

    problems = "\n".join(check_export(export, EXPECTED_CLASSES))
    assert "does NOT match" in problems
    assert "no label file" in problems

    (export / "classes.txt").write_text("\n".join(EXPECTED_CLASSES), encoding="utf-8")
    (export / "labels/x.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
    assert check_export(export, EXPECTED_CLASSES) == []
