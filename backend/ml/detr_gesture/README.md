# DETR Gesture Sandbox (Enhanced Gesture Engine — experimental)

Workflow adapted from Nick Renotte's
[SignDETR](https://github.com/nicknochnack/SignDETR) (MIT License); the
implementation here was written independently — see
[THIRD_PARTY_NOTICES.md](../../../THIRD_PARTY_NOTICES.md). Nick Renotte
does not endorse this project unless explicitly stated. SignDETR's
pretrained weights are third-party assets: they are not included here and
must never be represented as this project's own weights.

## What this is (and is not)

This directory is a **local training and testing sandbox** for a
DETR-style (ResNet-50 + transformer, Hungarian-matching loss) whole-sign
gesture detector — the model behind Gesture Mode's optional "Enhanced
Gesture Engine".

- **Training tooling, not the serving path.** The production runtime
  (`backend/recognition/detr_runtime.py`, behind the
  `ENABLE_DETR_GESTURE_ENGINE` + `ENABLE_FRAME_INFERENCE` flags, both
  default false) imports ONLY this sandbox's `model.py` and `config.py`
  to load bundles produced by `export_model.py`. The camera scripts,
  training loop, evaluation, and realtime preview here never run inside
  the app, and no route serves anything from this directory directly.
- **Privacy:** everything in this sandbox runs locally — collection,
  labeling, training, evaluation, realtime preview — so no frame leaves
  your machine during development. The *production* frame path exists
  only behind the double server flags plus an explicit per-user opt-in
  with a privacy notice, and is documented on the app's `/privacy` page:
  frames are processed in memory for one prediction, never logged, never
  stored.
- **Scope honesty:** six whole-sign classes is gesture detection, not
  ASL translation. Spelling Mode and the default Gesture Mode continue
  to use the existing MediaPipe landmark pipeline, untouched.

Classes (order is load-bearing — see `classes.json` and LABELING.md):

`hello`, `thank_you`, `i_love_you`, `stop`, `good`, `okay`

Current shipping target: `hello`, `thank_you`, `i_love_you`.
`stop`, `good`, and `okay` are optional later classes unless they meet
the same support, negative-split, and production-readiness gates.

## Setup

All Python dependencies are already in the backend venv
(`torch`, `torchvision`, `scipy`, `Pillow`, `opencv-python-headless`).
Run every command below **from this directory** with the backend venv
active:

```bash
cd backend/ml/detr_gesture
source ../../venv/bin/activate
```

**GUI preview note:** the venv ships the *headless* OpenCV build (no
windows), which is what production needs. `collect_images.py` and
`realtime_local.py` open preview windows, so for those two scripts layer
the GUI build on top locally:

```bash
pip install opencv-python==4.10.0.84
# revert to production parity afterwards:
pip install --force-reinstall opencv-python-headless==4.10.0.84
```

## Workflow

### 1. Collect images

```bash
# training set: 40-100 per class is a sensible starting range
python collect_images.py --split train --per-class 60 --delay 2 \
  --session-id s01_daylight_bedroom --signer-id-alias dtb \
  --lighting daylight --background bedroom --camera-distance close \
  --hand-used right --clothing-note dark_hoodie

# test set: 10-20 per class, ideally a different session/outfit/lighting
python collect_images.py --split test --per-class 20 --manual \
  --session-id s02_lamp_office --signer-id-alias dtb \
  --lighting lamp --background office --camera-distance far \
  --hand-used left --clothing-note light_shirt

# negative split: images only, no labels; at least 20 per category
# auto mode captures after a visible countdown; no SPACE key required
python collect_images.py --split negative --per-class 20 --countdown 3 --delay 1 \
  --session-id s03_mixed_negatives --signer-id-alias dtb \
  --lighting mixed --background cluttered_room --camera-distance mixed \
  --hand-used mixed --clothing-note dark_hoodie

# optional camera check without saving anything
python collect_images.py --split negative --preview-only
```

Keys: `q` quit, `s` skip current class. In auto mode, captures happen
after the visible countdown and do not require a keypress. In manual
mode, the capture key defaults to `SPACE`; the OpenCV preview window
must be focused for keypresses to register. You can change it with
`--capture-now-key`, for example `--capture-now-key c`.
Vary lighting, distance, left/right hand, background, and clothing across
captures — the model can only be as robust as the variety it sees.

Images land in `data/detr/{split}/images/`; a `metadata.jsonl` records
the intended class per shot (a review aid — **not** a label), plus the
recording context:

- `session_id`
- `signer_id_alias`
- `lighting`
- `background`
- `camera_distance`
- `hand_used`
- `clothing_note`

For `--split negative`, the prompt cycles hard-negative categories instead
of sign classes:

`no_hand`, `random_hand_movement`, `face_only`, `object_in_hand`,
`bad_lighting`, `background_clutter`, `open_palm_not_signing`,
`phone_in_hand`, `typing_keyboard`, `hand_resting`.

Collect at least **20 images per negative category** before running a
production-readiness evaluation. Before each negative category,
`collect_images.py` prints the category name, what to show, and how many
images it will capture. After every capture it prints the saved filename;
after each category it prints the category count. The negative split
saves images only, no labels; the `metadata.jsonl` `class_hint` is used
only to break down false positives by category. Vary lighting, distance,
background, clothing, face-only shots, empty-room/no-hand shots, and
natural non-sign hand movements. Do not sign in this split.

### Real-world collection protocol

Do not train a candidate shipping model from one desk, one shirt, one
lighting setup. Minimum collection target before treating DETR numbers as
credible:

- At least 3 recording sessions.
- At least 2 backgrounds.
- At least 2 lighting conditions.
- Left-hand and right-hand examples where the sign can be produced with either hand.
- Different clothing across at least one session.
- Close and far camera distances.
- At least 60 train images per shippable gesture: `hello`, `thank_you`, `i_love_you`.
- At least 20 test images per shippable gesture, from a different session when possible.
- At least 20 negative images per negative category.

Suggested split plan:

| Session | Split | Purpose |
|---|---|---|
| `s01_daylight_bedroom` | train | right hand, close distance, daylight, dark clothing |
| `s02_lamp_office` | train/test | left hand, far distance, lamp lighting, light clothing |
| `s03_mixed_negatives` | negative/test | no-hand and distractor frames, varied backgrounds |

Use `DATASET_CARD.md` to document the actual collected dataset before a
training run. If the validator warns about one session, missing metadata,
missing negative split, or low class support, the model can still be used
for experiments but should not be described as production-ready.

### 2. Review before labeling

Open `data/detr/train/images/` in a file browser and **delete** blurry
frames, motion smears, half-transitions between signs, and anything where
the sign isn't actually visible. Deleting a bad image now is free;
labeling it costs a click and training on it costs quality. (Filenames
start with the intended class, so sorting by name groups them.)

### 3. Label with Label Studio

Full instructions: [LABELING.md](LABELING.md). Short version: bounding
boxes around the signing hand(s), export **YOLO with images**, place the
export's `labels/`, `images/`, and `classes.txt` into
`data/detr/{split}/`, then verify with:

```bash
python labelstudio_config.py --check-export /path/to/unzipped-export
```

### 4. Validate

```bash
python validate_dataset.py --split train
python validate_dataset.py --split test
python validate_dataset.py --split negative
```

Fix every `[ERROR]` before training (train.py refuses otherwise). Treat
dataset breadth warnings seriously: one session, missing metadata, low
support, or missing negatives are how a detector gets fake confidence.

### 5. Train

```bash
python train.py --epochs 60 --batch-size 8
# resume:
python train.py --checkpoint runs/train_xxx/final.pt --epochs 80
```

Useful flags: `--lr`, `--lr-backbone`, `--num-queries`, `--save-every`,
`--device {auto,cuda,mps,cpu}`, `--seed`, `--no-pretrained-backbone`.
Outputs land in `runs/train_<timestamp>/`: `train_config.json`,
`metrics.json` (per-epoch train/val losses), periodic checkpoints,
`best.pt` (lowest val loss), `final.pt`.

The first pretrained-backbone run downloads ResNet-50 ImageNet weights
(~100 MB) via torchvision.

### 6. Evaluate + production-readiness report

Accuracy claims come from these two scripts and nowhere else. First,
collect hard negatives so false-positive behavior is measured, not
assumed (the report FAILS by default without them):

```bash
# auto mode is preferred for negatives so collection does not depend on
# the OpenCV preview window having keyboard focus
python collect_images.py --split negative --per-class 20 --countdown 3 --delay 1
python validate_dataset.py --split negative
```

Then run the evaluation (measures) and the report (judges):

```bash
python evaluate.py --checkpoint runs/train_xxx/best.pt
python evaluation_report.py --run-dir runs/eval_xxx   # path printed by evaluate
```

`evaluate.py` writes into `runs/{run_id}/`: `metrics.json` (per-class
precision/recall/F1 + TP IoU stats, confusion matrix + cross-class
confusion rates, confidence distributions, negative-image FP behavior by
capture category, batch-1 median/p95 latency), `detections.json` (raw
predictions for offline re-analysis), `confusion_matrix.png`, and
annotated `failure_cases/` (`fn_missed/`, `confused/`, `fp_background/`,
`fp_negative/`).

`evaluation_report.py` sweeps confidence thresholds offline, recommends
one (best micro-F1 subject to the negative-FP gate, ties break toward
the higher threshold), and applies the ship gates **per class — weak
classes are never averaged away**:

- precision ≥ 0.90 and recall ≥ 0.80 per shipped class
- confusion with any other class ≤ 10% of that class's examples
- negative-image FP rate ≤ 5%
- zero test support ⇒ experimental (unmeasured is not shippable)

Output: `report.json` + a printed verdict — production readiness
pass/fail with blockers, classes safe to ship, experimental classes with
explicit reasons, the recommended confidence threshold, and known
failure modes. Exit code 0/1, so it can gate CI. Loss curves are not
accuracy; don't quote a number that didn't come from this pipeline run
against the current checkpoint.

### Proxy Negative Evaluation

When manual webcam collection is not practical, the sandbox includes a
synthetic/proxy negative generator for engineering validation:

```bash
python generate_proxy_negatives.py --per-category 20 --overwrite-proxy
python validate_dataset.py --split negative
python evaluate.py --checkpoint runs/train_xxx/best.pt --split test
python evaluation_report.py --run-dir runs/eval_xxx
```

The generator creates 20 label-free JPEGs per negative category in
`data/detr/negative/images` and writes `metadata.jsonl` rows with
`source=proxy_generated`, `generated=true`, and
`limitation="synthetic/proxy negative image, not real-world webcam validation"`.
The image patterns are deliberately simple: empty synthetic scenes,
clutter/noise, dark low-contrast frames, face-like shapes, object/phone
shapes, keyboard-like rectangles, hand-resting shapes, open-palm-like
shapes, and random motion lines.

This can prove that negative metadata flows through evaluation, false
positive rates are computed by category/source, failure cases are saved,
and proxy-only negative data blocks production readiness. It **cannot**
prove real-world false-positive safety. A detector that is quiet on these
synthetic images may still fire on real hands, rooms, faces, phones,
lighting, backgrounds, or natural non-signing movement. DETR must remain
disabled until real webcam negatives or a credible external negative
dataset pass the same report gates.

### 7. Try it

```bash
# single image, prints JSON + writes an annotated copy
python infer_image.py --image data/detr/test/images/hello_xxx.jpg --checkpoint runs/train_xxx/best.pt

# local webcam preview (LOCAL ONLY -- never wire into the web backend,
# never use as the web app's webcam source)
python realtime_local.py --checkpoint runs/best_model.pt --camera 0 --threshold 0.8
```

Realtime controls: `q` quit · `+`/`-` adjust the confidence threshold
live in 0.05 steps · `s` save an annotated screenshot to
`runs/screenshots/`. Every inference frame with detections prints class,
confidence, normalized bbox, inference time, and FPS to the console
(`--quiet` to silence). Class names come from the checkpoint; if
`classes.json` has drifted since training, the script warns loudly at
startup.

### 8. Export a bundle (for a possible future integration)

```bash
python export_model.py --checkpoint runs/train_xxx/best.pt --torchscript
```

Produces a self-contained `.pt` (weights + classes + preprocessing
contract) with a JSON sidecar under `exports/`.

## Git hygiene

`data/`, `runs/`, `checkpoints/`, and `exports/` under this directory are
git-ignored (see the root `.gitignore`) and Docker-ignored. Collected
images contain faces — never commit them.

## Troubleshooting

- **`cv2.error` when a preview window opens** — headless OpenCV; see the
  GUI preview note under Setup.
- **`classes.txt does not match classes.json`** — the Label Studio label
  order drifted. Rebuild the labeling config with
  `python labelstudio_config.py` and re-export. Never reorder
  `classes.json`; only append.
- **MPS (Apple Silicon)** — inference (`evaluate.py`, `infer_image.py`,
  `realtime_local.py`) runs on MPS via `--device mps`/`auto`. TRAINING
  auto-falls back to CPU: torch 2.5's MultiheadAttention backward crashes
  on MPS ("view size is not compatible with input tensor's size and
  stride"), with no kernel-level workaround.
- **Train refuses to start** — run `validate_dataset.py` for the split;
  its error list is the fix list.
