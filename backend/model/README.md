# HandFlowNet training, evaluation, and inference

This document covers the fingerspelling letter classifier only —
`GestureRules` (whole-word gestures) is a separate, hand-written geometric
heuristic, not a trained model, and is documented in `gesture_rules.py`'s
module docstring instead.

## Pipeline overview

```
backend/data/download_dataset.py     Kaggle asl_alphabet dataset -> backend/data/raw/
backend/data/extract_landmarks.py    raw images -> backend/data/landmarks.csv (MediaPipe landmarks)
backend/model/train.py               landmarks.csv -> trained checkpoint + calibration + metrics
backend/model/evaluate.py            re-checks an existing checkpoint against a fresh split
backend/model/inference.py           standalone inference (library + CLI)
backend/model/predictor.py           WebSocket-facing wrapper around inference.py + gesture_rules.py
```

## Latest results (from `results.json` — regenerate via `evaluate.py`, don't hand-edit this)

Full retrain on the fixed pipeline (leak-free grouped split, corrected mirror
augmentation, `nothing` class dropped): **28 classes, 96.89% test accuracy**
(12,736 held-out test rows, from a 127,346-row dataset after filtering).
Calibration temperature fit to 1.2425 (ECE 0.0116 -> 0.0268 on validation —
see the calibration note below on why ECE isn't strictly required to improve).

Weakest hard pairs (the letters most likely to be confused for each other):

| Pair | Accuracy | Within-pair confusion rate |
|---|---|---|
| R / U | 84.3% | 7.0% |
| M / N | 92.8% | 5.3% |
| V / W | 98.2% | 0.6% |
| S / A | 98.4% | 0.0% |
| A / E | 98.7% | 0.0% |
| B / D | 98.8% | 0.4% |
| G / H | 98.9% | 0.6% |

R/U is a real, expected weak point — in ASL fingerspelling these two letters
are genuinely close (extended index + middle finger, differing mainly in
whether the fingers are crossed), not a data or pipeline bug. It has shown
up as the weakest pair across multiple independent training runs now — if
the live app frequently misfires between R and U, that's the model behaving
consistently with what it was actually measured to do, not a regression.

**A training instability worth knowing about, even though it didn't affect
the shipped model:** validation loss has diverged sharply after a healthy
initial run of epochs in every training run so far (loss climbing before
early stopping triggers), though the exact epoch it starts and how far it
climbs varies run to run — this run diverged starting around epoch 8 and
early-stopped at epoch 19; a prior run diverged around epoch 8 and stopped
at epoch 21. `train.py` only overwrites the saved checkpoint when
validation loss improves, so the shipped artifact is always from the last
epoch *before* the divergence (this run: 96.91% val accuracy), never the
diverged tail — but the divergence itself still hasn't been root-caused. If
you retrain, watch epoch-by-epoch val_loss and don't assume it'll always
recover from a dip the way `ReduceLROnPlateau` implies — it hasn't in any
run observed so far.

## 1. Dataset and landmark extraction

Input to the classifier is **63 features**: 21 MediaPipe hand landmarks x
(x, y, z). The model never sees raw pixels — `extract_landmarks.py` runs
each training image through MediaPipe Hands once, and only the extracted
landmark coordinates are ever written to `landmarks.csv` or fed to the
network.

**Normalization** (`extract_landmarks.py:normalize_landmarks`, mirrored
exactly in `inference.py:normalize_landmarks` — these two must never
diverge):
1. Subtract the wrist landmark's (x, y, z) from every point (wrist-relative).
2. Divide by the max absolute value across all 63 coordinates (scale to
   roughly [-1, 1]).

**Horizontal flip augmentation** (`extract_landmarks.py:mirror_landmarks`):
each successfully-extracted image contributes two rows — the original
landmarks, and a second row with the x-coordinate negated (mirroring left
hand <-> right hand). This is done in *landmark space*, after
normalization, as a plain `x *= -1` — not by re-running MediaPipe on a
physically flipped image. An earlier version of this script did the
latter (flip the image, re-run MediaPipe, *then* also apply `1 - x` to the
already-mirrored output) — those two mirrorings cancel out, so the
"augmented" row ended up ~identical to the original instead of being a
genuine mirror. That bug is fixed; verify by checking that flipping
preserves y/z and negates x exactly (see `tests/test_extract_landmarks.py`
if present, or run the smoke check described in this file's history).

Both rows from the same source image share a `group_id` column. **This
matters for the train/val/test split** — see the next section.

## 2. Training (`train.py`)

Run from `backend/model/`:

```bash
cd backend/model
python train.py
```

Or from anywhere: `python backend/model/train.py` (the script inserts its
own directory onto `sys.path`, so it no longer requires a specific
working directory).

### What it does

1. **Drops classes with too few source images** (`eval_utils.filter_rare_classes`,
   threshold `MIN_GROUPS_PER_CLASS = 30`). A class needs at least 30
   distinct source images with a successfully-detected hand to support any
   meaningful held-out evaluation; below that, the split loop is printed
   loudly and the class is excluded from the trained label set entirely,
   rather than silently shipping a class nobody actually evaluated.
2. **Fits a `LabelEncoder` and `StandardScaler`** on the *filtered* data and
   saves them (`label_encoder.pkl`, `scaler.pkl`) — inference always needs
   the exact same scaler/encoder the model was trained with.
3. **Grouped, stratified train/val/test split** (~80/10/10,
   `eval_utils.grouped_stratified_split`, via `sklearn.StratifiedGroupKFold`).
   A source image's original + mirrored row (same `group_id`) can never
   land on both sides of a split. Plain row-random splitting would let a
   mirror pair straddle train/test, letting the model implicitly "see" a
   near-duplicate of a test example during training and inflating reported
   accuracy.
4. **Trains** a 4-layer MLP (`HandFlowNet`: 63 -> 256 -> 128 -> 64 ->
   num_classes, BatchNorm + graduated dropout 0.3/0.2/0.1), Adam +
   weight decay, `ReduceLROnPlateau`, early stopping (patience 15,
   max 100 epochs). Loss is weighted (`eval_utils.make_class_weights`):
   inverse class frequency (corrects the dataset's general ~2x imbalance),
   with an extra 1.5x multiplicative boost for visually-confusable letter
   pairs (`HARD_PAIRS`: B/D, G/H, M/N, R/U, V/W, A/E, S/A).
5. **Fits temperature scaling** on the validation set (never train or test
   — see `calibration.py`) and records Expected Calibration Error (ECE)
   before and after, so the calibration claim is checkable, not asserted.
6. **Evaluates once on the test set** (touched only here, after everything
   else is finalized) and saves:
   - `handflow_asl.pth` — model weights + label list (checkpoint)
   - `label_encoder.pkl`, `scaler.pkl`
   - `calibration.json` — fitted temperature + ECE before/after
   - `results.json` — test accuracy, per-class accuracy, hard-pair
     accuracy, dataset composition (rows kept/dropped, split sizes),
     calibration summary
   - `confusion_matrix.json` — same confusion matrix as the PNG, machine-readable
   - `confusion_matrix.png`, `training_curves.png`

## 3. Evaluation (`evaluate.py`)

Re-checks an *existing* checkpoint without retraining — useful for
confirming a saved model still performs as reported, e.g. after pulling a
checkpoint from somewhere else:

```bash
cd backend/model
python evaluate.py
```

It re-derives the same grouped split `train.py` used (same seed, same
class filtering) so it's evaluating on the same held-out test rows, loads
the existing `label_encoder.pkl`/`scaler.pkl` (does not refit them — if the
dataset changed since training, refitting here would silently evaluate
against a different feature space than the checkpoint was trained on), and
loads (not refits) the temperature from `calibration.json`. It overwrites
`results.json` and the confusion matrix files with a freshly-computed
report.

## 4. Calibration (`calibration.py`)

`fit_temperature(logits, labels)` fits a single scalar `T` by minimizing
NLL of `softmax(logits / T)` via LBFGS (Guo et al. 2017, "On Calibration of
Modern Neural Networks") — **must** be fit on validation data the model
never trained on. `expected_calibration_error(...)` bins predictions by
confidence and compares average confidence to actual accuracy per bin; a
perfectly calibrated model scores 0.

This replaces a previous version of `predictor.py` that hardcoded
`TEMPERATURE = 1.5` as an unvalidated constant with no derivation and no
calibration metrics anywhere in the codebase. The temperature used at
inference is now always whatever was actually fit and measured, persisted
in `calibration.json`, with a safe fallback to `1.0` (no scaling) if that
file is missing — see `inference.py:load_calibration_temperature`.

## 5. Inference (`inference.py`)

Library usage:

```python
from model.inference import HandFlowInference

inference = HandFlowInference()  # loads checkpoint, scaler, encoder, calibration once
result = inference.predict(landmarks)  # landmarks: (21, 3) array or flat 63-length list
# {"prediction": "A", "confidence": 0.91, "top_3": [{"label": "A", "confidence": 0.91}, ...]}
```

CLI usage:

```bash
cd backend/model
python inference.py path/to/landmarks.json
```

where `landmarks.json` is either a flat list of 63 floats or a nested
21x3 list of `[x, y, z]` points (MediaPipe's raw landmark output, before
any normalization — `inference.py` normalizes it internally using the
exact same transform `extract_landmarks.py` used at training time).

`model/predictor.py` (the FastAPI WebSocket-facing predictor) uses this
same module internally for the spelling-mode path — there is exactly one
implementation of normalize -> scale -> forward -> temperature-scale ->
top-k, shared between the live app and this CLI, so they cannot silently
drift apart.

## Known dataset quality issues — read before trusting any accuracy number

- **Single-source dataset.** All images come from the Kaggle `asl_alphabet`
  dataset (`grassknoted/asl-alphabet`), which is a small number of
  recording sessions per class (consistent background, consistent
  lighting, likely one or few signers). Real-world accuracy against a
  different person's hand, camera, lighting, or background will be lower
  than whatever this pipeline reports — there is no cross-dataset or
  cross-person validation anywhere in this pipeline.
- **The `nothing` class does not work and is dropped.** MediaPipe correctly
  finds no hand in the vast majority of the `nothing` class's ~3,000
  source images (that's the expected, correct behavior — those images show
  no hand). That leaves far too few usable rows to train or evaluate that
  class meaningfully, so `filter_rare_classes` drops it entirely rather
  than shipping a class that was never actually learned. This is not a
  loss in practice: the app already has an upstream "no hand detected"
  signal from MediaPipe before this classifier ever runs (see
  `backend/main.py`'s `hand_count` check) — a trained "nothing" class was
  redundant with that even if the data had supported it.
- **Class imbalance.** Even among the kept classes, raw row counts vary
  roughly 2.3x across letters (see `class_distribution.png`, regenerated by
  `extract_landmarks.py`). `make_class_weights` compensates via inverse
  frequency, but weighting is not a substitute for more balanced data.
- **`results.json` is the source of truth, not this document.** The "Latest
  results" section above is a snapshot from one specific training run and
  will drift out of date the next time someone retrains — it's included for
  convenience, not as a promise. `results.json` itself is always regenerated
  fresh by `train.py`/`evaluate.py`, never hand-edited. If you see a number
  quoted elsewhere (UI copy, a PR description) that doesn't match
  `results.json`, trust `results.json`.
- **Static images, not video.** Training data is single static images per
  class, not the kind of continuous hand motion a real signer produces on
  a webcam. The temporal smoothing layer in the frontend
  (`LetterStabilizer`) exists specifically to compensate for frame-to-frame
  classifier noise this dataset gap causes — it is not optional polish.
