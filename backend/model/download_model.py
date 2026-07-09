"""
Downloads the HandFlowNet model artifacts from a persistent public URL if
they don't already exist locally.

Nothing in backend/model/ that ends in .pth/.pkl/.json is committed to
git (this repo has essentially no commit history beyond the initial
scaffold, so "gitignored" and "just doesn't exist after a fresh clone"
are the same problem in practice) — so a plain `docker build` or a fresh
checkout has none of these files. This script is the deploy-time bridge:
set MODEL_PTH_URL / MODEL_SCALER_URL / MODEL_LABEL_ENCODER_URL (and
optionally MODEL_CALIBRATION_URL) to wherever you uploaded the trained
artifacts after running model/train.py (GitHub Releases, S3, R2,
HuggingFace Hub — anywhere that serves a stable direct-download URL).

Usage: python model/download_model.py
Called automatically by the Dockerfile (at build time, best-effort) and
by the container's start command (at runtime, required).
"""

from __future__ import annotations

import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

MODEL_DIR = Path(__file__).parent

# calibration.json is deliberately not "required": model/inference.py's
# load_calibration_temperature() already falls back to an uncalibrated
# temperature (1.0) if the file is missing or unreadable — the model
# still loads and predicts correctly without it, just without confidence
# calibration. The other three are hard-required: HandFlowInference.__init__
# opens them directly with no fallback, so the app cannot start without them.
ARTIFACTS = {
    "handflow_asl.pth": {
        "url_env": "MODEL_PTH_URL",
        "required": True,
    },
    "scaler.pkl": {
        "url_env": "MODEL_SCALER_URL",
        "required": True,
    },
    "label_encoder.pkl": {
        "url_env": "MODEL_LABEL_ENCODER_URL",
        "required": True,
    },
    "calibration.json": {
        "url_env": "MODEL_CALIBRATION_URL",
        "required": False,
    },
}


def download_if_missing(model_dir: Path = MODEL_DIR) -> None:
    missing_required: list[str] = []

    for filename, cfg in ARTIFACTS.items():
        path = model_dir / filename

        if path.exists():
            print(f"[model] {filename} already present, skipping download")
            continue

        url = os.environ.get(cfg["url_env"], "")

        if not url:
            if cfg["required"]:
                missing_required.append(filename)
                print(
                    f"[model] ERROR: {filename} missing and no URL configured "
                    f"(set the {cfg['url_env']} environment variable)"
                )
            else:
                print(
                    f"[model] {filename} missing and no URL configured — "
                    f"continuing without it (set {cfg['url_env']} to enable it)"
                )
            continue

        print(f"[model] Downloading {filename} from {url}...")
        try:
            urllib.request.urlretrieve(url, path)
        except (urllib.error.URLError, OSError) as exc:
            # A partially-written file here would look "present" on the next
            # run and silently ship a corrupt artifact — remove it so a
            # retry actually retries instead of skipping.
            path.unlink(missing_ok=True)
            print(f"[model] ERROR: failed to download {filename} from {url}: {exc}")
            if cfg["required"]:
                missing_required.append(filename)
            continue

        size_kb = path.stat().st_size // 1024
        print(f"[model] {filename} downloaded ({size_kb}KB)")

    if missing_required:
        print(f"\n[model] FATAL: required artifacts missing: {missing_required}")
        print("[model] Either:")
        print(
            "  1. Set "
            + ", ".join(ARTIFACTS[name]["url_env"] for name in missing_required)
            + " to a persistent URL for each missing file"
        )
        print("  2. Or run model/train.py locally (requires Kaggle credentials — see DEPLOYMENT.md)")
        sys.exit(1)


if __name__ == "__main__":
    download_if_missing()
