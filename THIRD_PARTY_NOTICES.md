# Third-Party Notices

This file records third-party projects whose work HANDFLOW (also referred
to as SIGNIFY in project documents) uses, adapts, or draws ideas from,
beyond the packaged dependencies already listed in
`backend/requirements.txt` and `frontend/package.json`.

---

## SignDETR — Nick Renotte

- **Project:** SignDETR
- **Author:** Nick Renotte ([nicknochnack](https://github.com/nicknochnack))
- **Repository:** https://github.com/nicknochnack/SignDETR
- **License:** MIT License, as declared in the SignDETR README at the time
  of review (2026-07-07). No standalone `LICENSE` file was present in the
  repository at that time; if one is added upstream, its terms govern.

### Scope of use

HANDFLOW's experimental DETR gesture sandbox
(`backend/ml/detr_gesture/`) adapts the **workflow and pipeline
structure** demonstrated by SignDETR:

- the dataset layout of paired `images/` and `labels/` folders under
  `train/` and `test/` splits,
- YOLO-format bounding-box labels produced with Label Studio's
  "YOLO with images" export,
- a webcam image-collection script driven by a class list,
- a class list kept in a JSON config file,
- separate train / evaluate / realtime scripts, with a confidence
  threshold applied at realtime inference,
- a DETR-style detector (ResNet-50 backbone, transformer, class head,
  bounding-box head, Hungarian matching loss).

The Python implementation in `backend/ml/detr_gesture/` was **written
independently** for this project; no SignDETR source code was copied.
File headers in that directory carry the attribution
"Adapted from nicknochnack/SignDETR under MIT License" to credit the
workflow and structure they follow.

### What is NOT used

- **No pretrained weights.** SignDETR's `pretrained/` checkpoints are
  third-party assets. They are not included in, distributed with, or
  loaded by this repository, and they must never be represented as
  original HANDFLOW/SIGNIFY weights. All DETR checkpoints used here are
  trained from scratch (ImageNet-initialized backbone aside — see the
  torchvision note below).
- **No media assets** (e.g., `Cheatsheet.png`).

### Training data (updated 2026-07-08)

Local development DETR checkpoints have been trained on the **SignDETR
dataset** (the `data/train` + `data/test` images and YOLO labels from the
repository above, used under its MIT declaration): 100 train / 15 test
images covering three classes (hello, iloveyou, thankyou), captured and
labeled by Nick Renotte. Handling:

- The images are **not committed to or redistributed by this
  repository** — the dataset directory is git-ignored (the images contain
  Mr. Renotte's likeness) and Docker-ignored.
- Any accuracy/evaluation numbers derived from this data describe
  performance **on his capture conditions (one signer, one room)** and
  are labeled as such wherever quoted; they must not be presented as
  general-population performance.
- Model weights trained on this data are original HANDFLOW/SIGNIFY
  artifacts, but their training-data provenance is this dataset and is
  disclosed here.

### Endorsement

Nick Renotte does not endorse HANDFLOW/SIGNIFY unless explicitly stated.
Attribution here is credit for his published work, not a claim of
affiliation, sponsorship, or review.

### Current DETR status

The DETR Enhanced Gesture Engine is implemented but disabled by default
and evaluation-gated. A proxy/synthetic negative dataset exists only to
validate the evaluation pipeline; it is not real-world webcam validation.
Production DETR requires real negative data or a credible external
negative dataset before any class can be exposed. `thank_you` is only a
local/demo experimental candidate, and no DETR gesture is currently
production-safe.

---

## DETR — "End-to-End Object Detection with Transformers"

- **Paper:** Carion, Massa, Synnaeve, Usunier, Kirillov, Zagoruyko
  (Facebook AI), *End-to-End Object Detection with Transformers*,
  ECCV 2020. https://arxiv.org/abs/2005.12872
- **Reference implementation:** https://github.com/facebookresearch/detr
  (Apache License 2.0)

The sandbox model follows the architectural concepts published in the
DETR paper (CNN backbone + transformer encoder-decoder, learned object
queries, set-based Hungarian matching with classification, L1, and
generalized-IoU losses). The implementation here is original code built
on standard PyTorch/torchvision components; it does not vendor code from
the facebookresearch/detr repository.

---

## torchvision ResNet-50 ImageNet weights

- **Project:** torchvision (BSD-3-Clause),
  https://github.com/pytorch/vision

When training with a pretrained backbone (the default), torchvision
downloads ResNet-50 ImageNet weights at first use. Those weights are
distributed by the PyTorch project and are not stored in this repository.
