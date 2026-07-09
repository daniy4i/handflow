"""Generate synthetic/proxy negative images for DETR pipeline testing.

This is an engineering tool, not a real-world validation dataset. It
creates label-free negative images and metadata so evaluate.py and
evaluation_report.py can exercise false-positive accounting end to end.
Do not use proxy negatives as production evidence.
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):  # running as a plain script
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import random
from datetime import datetime, timezone
from typing import Callable, Dict, List, Tuple

from PIL import Image, ImageDraw, ImageFilter

from ml.detr_gesture.config import DEFAULT_DATA_ROOT, NEGATIVE_CATEGORIES, split_dirs

IMAGE_SIZE = (640, 480)
PROXY_SOURCE = "proxy_generated"
PROXY_LIMITATION = "synthetic/proxy negative image, not real-world webcam validation"


def _color(rng: random.Random, base: Tuple[int, int, int], jitter: int = 20) -> Tuple[int, int, int]:
    return tuple(max(0, min(255, channel + rng.randint(-jitter, jitter))) for channel in base)


def _background(rng: random.Random, base: Tuple[int, int, int] = (145, 145, 145)) -> Image.Image:
    image = Image.new("RGB", IMAGE_SIZE, _color(rng, base, 30))
    draw = ImageDraw.Draw(image)
    for _ in range(rng.randint(2, 6)):
        x1 = rng.randint(0, IMAGE_SIZE[0] - 80)
        y1 = rng.randint(0, IMAGE_SIZE[1] - 60)
        x2 = x1 + rng.randint(40, 180)
        y2 = y1 + rng.randint(30, 140)
        draw.rectangle((x1, y1, x2, y2), fill=_color(rng, base, 45), outline=_color(rng, base, 55))
    return image


def draw_no_hand(rng: random.Random) -> Image.Image:
    image = _background(rng, (150, 160, 165))
    draw = ImageDraw.Draw(image)
    draw.line((0, 360 + rng.randint(-20, 20), 640, 350 + rng.randint(-20, 20)), fill=(95, 100, 105), width=3)
    return image


def draw_random_hand_movement(rng: random.Random) -> Image.Image:
    image = _background(rng, (130, 135, 145))
    draw = ImageDraw.Draw(image, "RGBA")
    for _ in range(12):
        pts = [(rng.randint(80, 560), rng.randint(90, 390)) for _ in range(3)]
        draw.line(pts, fill=(210, 170, 130, 90), width=rng.randint(8, 18), joint="curve")
    return image.filter(ImageFilter.GaussianBlur(radius=1.2))


def draw_face_only(rng: random.Random) -> Image.Image:
    image = _background(rng, (125, 135, 150))
    draw = ImageDraw.Draw(image)
    cx, cy = 320 + rng.randint(-45, 45), 185 + rng.randint(-25, 25)
    skin = _color(rng, (198, 148, 110), 22)
    draw.ellipse((cx - 70, cy - 90, cx + 70, cy + 90), fill=skin, outline=(80, 60, 50), width=2)
    draw.ellipse((cx - 32, cy - 20, cx - 18, cy - 6), fill=(35, 35, 35))
    draw.ellipse((cx + 18, cy - 20, cx + 32, cy - 6), fill=(35, 35, 35))
    draw.arc((cx - 35, cy + 22, cx + 35, cy + 58), 10, 170, fill=(80, 40, 45), width=3)
    draw.rectangle((cx - 95, cy + 90, cx + 95, 480), fill=_color(rng, (60, 80, 120), 35))
    return image


def draw_object_in_hand(rng: random.Random) -> Image.Image:
    image = _background(rng, (135, 140, 130))
    draw = ImageDraw.Draw(image)
    ox, oy = rng.randint(220, 360), rng.randint(165, 260)
    draw.ellipse((ox - 110, oy + 45, ox + 80, oy + 110), fill=_color(rng, (190, 145, 105), 18))
    draw.rectangle((ox - 45, oy - 35, ox + 105, oy + 55), fill=_color(rng, (80, 110, 150), 40), outline=(35, 40, 45), width=3)
    return image


def draw_bad_lighting(rng: random.Random) -> Image.Image:
    image = _background(rng, (28, 28, 35)).filter(ImageFilter.GaussianBlur(radius=0.8))
    overlay = Image.new("RGB", IMAGE_SIZE, (0, 0, 0))
    draw = ImageDraw.Draw(overlay, "RGBA")
    draw.ellipse((rng.randint(260, 520), rng.randint(-80, 120), 780, 360), fill=(120, 120, 95, 65))
    return Image.blend(image, overlay, 0.55)


def draw_background_clutter(rng: random.Random) -> Image.Image:
    image = _background(rng, (120, 125, 130))
    draw = ImageDraw.Draw(image, "RGBA")
    for _ in range(45):
        x1, y1 = rng.randint(0, 620), rng.randint(0, 460)
        x2, y2 = x1 + rng.randint(12, 80), y1 + rng.randint(8, 60)
        color = (rng.randint(30, 230), rng.randint(30, 230), rng.randint(30, 230), rng.randint(95, 210))
        if rng.random() < 0.55:
            draw.rectangle((x1, y1, x2, y2), fill=color)
        else:
            draw.ellipse((x1, y1, x2, y2), fill=color)
    return image


def draw_open_palm_not_signing(rng: random.Random) -> Image.Image:
    image = _background(rng, (130, 140, 150))
    draw = ImageDraw.Draw(image)
    cx, cy = 320 + rng.randint(-60, 60), 265 + rng.randint(-25, 25)
    skin = _color(rng, (196, 145, 105), 20)
    draw.ellipse((cx - 55, cy - 55, cx + 55, cy + 55), fill=skin)
    for dx in (-45, -20, 5, 30, 55):
        draw.rounded_rectangle((cx + dx - 10, cy - 130, cx + dx + 12, cy - 38), radius=10, fill=skin)
    draw.rounded_rectangle((cx - 85, cy - 20, cx - 40, cy + 18), radius=16, fill=skin)
    return image


def draw_phone_in_hand(rng: random.Random) -> Image.Image:
    image = _background(rng, (125, 130, 140))
    draw = ImageDraw.Draw(image)
    cx, cy = 320 + rng.randint(-45, 45), 240 + rng.randint(-25, 25)
    skin = _color(rng, (190, 140, 105), 18)
    draw.ellipse((cx - 80, cy + 20, cx + 90, cy + 90), fill=skin)
    draw.rounded_rectangle((cx - 42, cy - 85, cx + 42, cy + 70), radius=12, fill=(25, 28, 32), outline=(5, 5, 5), width=4)
    draw.rectangle((cx - 32, cy - 62, cx + 32, cy + 44), fill=_color(rng, (45, 75, 100), 18))
    return image


def draw_typing_keyboard(rng: random.Random) -> Image.Image:
    image = _background(rng, (145, 145, 150))
    draw = ImageDraw.Draw(image)
    start_x, start_y = 115, 260
    for row in range(4):
        for col in range(11):
            x = start_x + col * 38 + row * 7
            y = start_y + row * 28
            draw.rounded_rectangle((x, y, x + 29, y + 19), radius=4, fill=_color(rng, (35, 38, 42), 8))
    skin = _color(rng, (190, 145, 110), 16)
    draw.ellipse((210, 185, 325, 245), fill=skin)
    draw.ellipse((335, 188, 455, 248), fill=skin)
    return image


def draw_hand_resting(rng: random.Random) -> Image.Image:
    image = _background(rng, (135, 130, 120))
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 310, 640, 480), fill=_color(rng, (95, 80, 65), 20))
    skin = _color(rng, (190, 145, 110), 18)
    draw.ellipse((175, 280, 350, 370), fill=skin)
    draw.ellipse((330, 282, 500, 372), fill=skin)
    return image


DRAWERS: Dict[str, Callable[[random.Random], Image.Image]] = {
    "no_hand": draw_no_hand,
    "random_hand_movement": draw_random_hand_movement,
    "face_only": draw_face_only,
    "object_in_hand": draw_object_in_hand,
    "bad_lighting": draw_bad_lighting,
    "background_clutter": draw_background_clutter,
    "open_palm_not_signing": draw_open_palm_not_signing,
    "phone_in_hand": draw_phone_in_hand,
    "typing_keyboard": draw_typing_keyboard,
    "hand_resting": draw_hand_resting,
}


def metadata_row(filename: str, category: str, index: int, seed: int) -> dict:
    return {
        "schema_version": 2,
        "filename": filename,
        "class_hint": category,
        "split": "negative",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "camera_id": "synthetic",
        "capture_mode": "proxy_generated",
        "session_id": "proxy_negative_synthetic_v1",
        "signer_id_alias": "none_proxy_generated",
        "lighting": "synthetic",
        "background": "synthetic",
        "camera_distance": "synthetic",
        "hand_used": "synthetic_or_none",
        "clothing_note": "synthetic",
        "source": PROXY_SOURCE,
        "generated": True,
        "proxy_generator": "generate_proxy_negatives.py",
        "proxy_index": index,
        "seed": seed,
        "limitation": PROXY_LIMITATION,
    }


def generate_proxy_dataset(
    data_root: Path = DEFAULT_DATA_ROOT,
    per_category: int = 20,
    seed: int = 20260708,
    overwrite_proxy: bool = False,
) -> Dict[str, int]:
    dirs = split_dirs(data_root, "negative")
    images_dir = dirs["images"]
    labels_dir = dirs["labels"]
    metadata_path = dirs["metadata"]
    images_dir.mkdir(parents=True, exist_ok=True)

    if labels_dir.is_dir() and any(labels_dir.iterdir()):
        raise RuntimeError(f"negative split must be label-free, but {labels_dir} contains files")

    existing_images = sorted(p for p in images_dir.iterdir() if p.is_file())
    if existing_images and not overwrite_proxy:
        raise RuntimeError(
            f"{images_dir} already contains images; rerun with --overwrite-proxy "
            "only if you intend to replace proxy-generated negatives"
        )
    if overwrite_proxy:
        for path in existing_images:
            path.unlink()

    rng = random.Random(seed)
    rows: List[dict] = []
    counts: Dict[str, int] = {}
    for category in NEGATIVE_CATEGORIES:
        drawer = DRAWERS[category]
        counts[category] = 0
        for idx in range(per_category):
            filename = f"{category}_proxy_{idx + 1:03d}.jpg"
            image = drawer(rng)
            image.save(images_dir / filename, format="JPEG", quality=90)
            rows.append(metadata_row(filename, category, idx + 1, seed))
            counts[category] += 1

    metadata_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--per-category", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260708)
    parser.add_argument("--overwrite-proxy", action="store_true")
    args = parser.parse_args()

    counts = generate_proxy_dataset(
        data_root=args.data_root,
        per_category=args.per_category,
        seed=args.seed,
        overwrite_proxy=args.overwrite_proxy,
    )
    print("proxy negative dataset generated")
    for category, count in counts.items():
        print(f"  {category:>24}: {count}")
    print(f"metadata source: {PROXY_SOURCE}")
    print(f"limitation: {PROXY_LIMITATION}")
    print("validation command: python validate_dataset.py --split negative")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
