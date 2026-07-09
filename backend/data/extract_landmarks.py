from __future__ import annotations

from collections import Counter
from pathlib import Path

import cv2
import matplotlib
import mediapipe as mp
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from tqdm import tqdm


BACKEND_DIR = Path(__file__).resolve().parents[1]
TRAIN_DIR = BACKEND_DIR / "data" / "raw" / "asl_alphabet" / "asl_alphabet_train"
OUTPUT_CSV = BACKEND_DIR / "data" / "landmarks.csv"
DISTRIBUTION_PNG = BACKEND_DIR / "data" / "class_distribution.png"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def landmark_columns() -> list[str]:
    # group_id: shared by a source image's original row and its mirrored
    # row. Nothing downstream should ever split those two rows across
    # train/val/test — see model/eval_utils.py's grouped_stratified_split.
    columns = ["label", "group_id"]
    for index in range(21):
        columns.extend([f"lm{index}_x", f"lm{index}_y", f"lm{index}_z"])
    return columns


def normalize_landmarks(landmarks: np.ndarray) -> np.ndarray:
    """
    landmarks: (21, 3) raw MediaPipe landmark coordinates.
    Wrist-relative, max-abs scaled. This exact transform must be
    reproduced at inference time (model/inference.py) or the model sees a
    different feature distribution than it was trained on.
    """
    wrist = landmarks[0].copy()
    normalized = landmarks - wrist
    scale = np.max(np.abs(normalized))

    if scale > 0:
        normalized = normalized / scale

    return normalized


def mirror_landmarks(normalized_landmarks: np.ndarray) -> np.ndarray:
    """
    Horizontally mirror already wrist-normalized landmarks by negating x.

    This must run on *normalized* (wrist-centered) coordinates, not raw
    image-space [0, 1] coordinates — mirroring around the wrist (x=0 after
    centering) is a plain negation. Mirroring in image space would require
    `1 - x` instead, and applying that on top of also flipping the source
    image (as a previous version of this script did) cancels itself out:
    running MediaPipe on a physically flipped image already yields mirrored
    landmarks, so an *additional* `1 - x` maps them back to ~the original
    pose. That bug produced near-duplicate "augmented" rows instead of
    genuine mirror pairs, and running MediaPipe twice per image was also
    twice the work for no benefit. Mirroring the already-extracted,
    already-normalized landmarks directly avoids both problems and only
    needs one MediaPipe pass per source image.
    """
    mirrored = normalized_landmarks.copy()
    mirrored[:, 0] *= -1.0
    return mirrored


def extract_hand_landmarks(
    hands: mp.solutions.hands.Hands,
    image: np.ndarray,
) -> np.ndarray | None:
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_image)

    if not results.multi_hand_landmarks:
        return None

    landmarks = results.multi_hand_landmarks[0]
    landmark_array = np.array(
        [[landmark.x, landmark.y, landmark.z] for landmark in landmarks.landmark],
        dtype=np.float32,
    )
    return landmark_array


def iter_images() -> list[tuple[str, Path]]:
    train_dir = resolve_train_dir()

    if not train_dir.exists():
        raise FileNotFoundError(
            f"Training dataset not found at {train_dir}. "
            "Run backend/data/download_dataset.py first."
        )

    images: list[tuple[str, Path]] = []

    for class_dir in sorted(path for path in train_dir.iterdir() if path.is_dir()):
        for image_path in sorted(class_dir.iterdir()):
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                images.append((class_dir.name, image_path))

    return images


def resolve_train_dir() -> Path:
    if TRAIN_DIR.exists():
        direct_classes = [
            path
            for path in TRAIN_DIR.iterdir()
            if path.is_dir()
            and any(
                image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS
                for image_path in path.iterdir()
            )
        ]

        if direct_classes:
            return TRAIN_DIR

    nested_train_dir = TRAIN_DIR / "asl_alphabet_train"

    if nested_train_dir.exists():
        return nested_train_dir

    return TRAIN_DIR


def save_distribution_plot(class_counts: Counter[str]) -> None:
    labels = list(class_counts.keys())
    counts = [class_counts[label] for label in labels]

    plt.figure(figsize=(14, 6))
    plt.bar(labels, counts, color="#2563eb")
    plt.title("HANDFLOW Landmark Class Distribution (post-extraction, incl. mirror augmentation)")
    plt.xlabel("Class")
    plt.ylabel("Rows")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(DISTRIBUTION_PNG)
    plt.close()


def main() -> None:
    rows: list[list[float | str]] = []
    skipped = 0
    class_counts: Counter[str] = Counter()
    images = iter_images()

    hands_solution = mp.solutions.hands
    group_id = 0

    with hands_solution.Hands(
        static_image_mode=True,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        for label, image_path in tqdm(images, desc="Extracting landmarks"):
            image = cv2.imread(str(image_path))

            if image is None:
                skipped += 1
                continue

            raw = extract_hand_landmarks(hands, image)

            if raw is None:
                skipped += 1
                continue

            normalized = normalize_landmarks(raw)
            mirrored = mirror_landmarks(normalized)

            rows.append([label, group_id, *normalized.reshape(-1).tolist()])
            rows.append([label, group_id, *mirrored.reshape(-1).tolist()])
            class_counts[label] += 2
            group_id += 1

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    dataframe = pd.DataFrame(rows, columns=landmark_columns())
    dataframe.to_csv(OUTPUT_CSV, index=False)
    save_distribution_plot(class_counts)

    print(f"Total rows: {len(dataframe)} ({group_id} source images x 2, original + mirrored)")
    print(f"Skipped images (no hand detected or unreadable): {skipped}")
    print("Rows per class:")

    for label in sorted(class_counts):
        print(f"  {label}: {class_counts[label]}")

    print(f"Saved landmarks to {OUTPUT_CSV}")
    print(f"Saved class distribution plot to {DISTRIBUTION_PNG}")


if __name__ == "__main__":
    main()
