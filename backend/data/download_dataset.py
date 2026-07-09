from __future__ import annotations

import shutil
import subprocess
import zipfile
from collections import Counter
from pathlib import Path


BACKEND_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = BACKEND_DIR / "data" / "raw"
ASL_DIR = RAW_DIR / "asl_alphabet"
TRAIN_DIR = ASL_DIR / "asl_alphabet_train"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def kaggle_command() -> list[str] | None:
    kaggle_path = shutil.which("kaggle")

    if kaggle_path:
        return [kaggle_path]

    venv_kaggle = BACKEND_DIR / "venv" / "bin" / "kaggle"

    if venv_kaggle.exists():
        return [str(venv_kaggle)]

    print("Kaggle CLI is not installed.")
    print("Install it with:")
    print("  pip install kaggle")
    print("Then configure credentials:")
    print("  mkdir -p ~/.kaggle")
    print("  mv kaggle.json ~/.kaggle/kaggle.json")
    print("  chmod 600 ~/.kaggle/kaggle.json")
    return None


def run_kaggle_download(kaggle: list[str], dataset: str) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    command = [
        *kaggle,
        "datasets",
        "download",
        "-d",
        dataset,
        "-p",
        str(RAW_DIR),
    ]
    subprocess.run(command, check=True)


def unzip_archives() -> None:
    ASL_DIR.mkdir(parents=True, exist_ok=True)

    for archive_path in RAW_DIR.glob("*.zip"):
        destination = ASL_DIR if archive_path.stem == "asl-alphabet" else RAW_DIR / archive_path.stem
        destination.mkdir(parents=True, exist_ok=True)
        print(f"Unzipping {archive_path.name} to {destination}")
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(destination)


def resolve_train_dir() -> Path:
    if any(path.is_dir() for path in TRAIN_DIR.iterdir()) if TRAIN_DIR.exists() else False:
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


def summarize_dataset() -> None:
    train_dir = resolve_train_dir()

    if not train_dir.exists():
        print(f"Training directory not found: {train_dir}")
        return

    class_counts: Counter[str] = Counter()

    for class_dir in sorted(path for path in train_dir.iterdir() if path.is_dir()):
        image_count = sum(
            1
            for image_path in class_dir.iterdir()
            if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS
        )
        class_counts[class_dir.name] = image_count

    print("\nDataset summary")
    print("Class names:")
    print(", ".join(class_counts.keys()))
    print("\nImages per class:")

    for class_name, image_count in class_counts.items():
        print(f"  {class_name}: {image_count}")

    print(f"\nTotal image count: {sum(class_counts.values())}")


def main() -> None:
    kaggle = kaggle_command()

    if not kaggle:
        return

    print("Downloading ASL alphabet training dataset...")
    run_kaggle_download(kaggle, "grassknoted/asl-alphabet")

    print("Downloading ASL alphabet test dataset...")
    run_kaggle_download(kaggle, "danrasband/asl-alphabet-test")

    unzip_archives()
    summarize_dataset()


if __name__ == "__main__":
    main()
