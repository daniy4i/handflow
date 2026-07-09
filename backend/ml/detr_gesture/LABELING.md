# Labeling with Label Studio (YOLO export)

Bounding-box labeling for the DETR gesture sandbox, following the
SignDETR workflow (Label Studio → "YOLO with images" export). Read the
warnings at the bottom before your first session.

## 1. Install and start Label Studio

Label Studio is a heavy standalone app — keep it **out of the backend
venv**. Either of these works:

```bash
# one-off, no install (recommended; mirrors SignDETR's uv-based usage)
uvx label-studio

# or a dedicated venv
python3 -m venv ~/.venvs/label-studio && ~/.venvs/label-studio/bin/pip install label-studio
~/.venvs/label-studio/bin/label-studio
```

It opens at `http://localhost:8080`; create a local account on first run.

## 2. Create the train project

1. **Create Project** → name it `SIGNIFY gestures — train`.
2. **Data Import** → upload the images from
   `backend/ml/detr_gesture/data/detr/train/images/`
   (drag the files in, or "Upload Files"). Do **not** mix test images
   into this project — make a second project for test later.
3. **Labeling Setup** → choose **Object Detection with Bounding Boxes**.

## 3. Add the labels — order matters

Generate the labeling config from `classes.json` so the order can't
drift:

```bash
cd backend/ml/detr_gesture
python labelstudio_config.py
```

Paste the printed XML into the project's **Labeling Interface → Code**
box, replacing the template's contents. If you add labels by hand
instead, they must be in exactly this order:

`hello`, `thank_you`, `i_love_you`, `stop`, `good`, `okay`

**Why order matters:** YOLO label files store a class *index*, not a
name. Label Studio assigns indices from the order labels appear in the
labeling config, and this repo maps indices back through `classes.json`.
If the orders differ, every box trains as the wrong class — silently.
The validator's `classes.txt` check exists to catch exactly this.

## 4. Label

- Draw a box around the **signing hand(s)** and the immediate signing
  area (e.g., include both hands for a two-handed sign, include the
  thumb-to-chin contact for `thank_you`). Do **not** box the whole
  person — the sign is the hand.
- Keyboard shortcuts: press `1`–`6` to select the class, drag to draw,
  then **Submit** (Ctrl/Cmd+Enter) and the next image loads.
- One box per visible sign; most frames have exactly one.
- If a frame turns out to be junk (blurry, mid-transition), delete the
  task rather than guessing a box.

## 5. Export — "YOLO with images"

**Export** → format **YOLO with images** → download the zip. Unzip it;
you'll see:

```text
images/      # copies of the labeled images (Label Studio may rename them)
labels/      # one .txt per image: <class_id> <cx> <cy> <w> <h>
classes.txt  # label order used for the indices
notes.json
```

Verify it before copying anything:

```bash
python labelstudio_config.py --check-export /path/to/unzipped-export
```

## 6. Place the export into the split

Treat the export zip as the **source of truth for image↔label pairing**
(Label Studio can prefix/rename uploaded files, so the exported
`images/` are what the exported `labels/` actually refer to):

```bash
SPLIT=backend/ml/detr_gesture/data/detr/train
EXPORT=/path/to/unzipped-export

# archive the raw captures, then install the export as the split
mv "$SPLIT/images" "$SPLIT/images_raw_backup"
cp -R "$EXPORT/images"  "$SPLIT/images"
cp -R "$EXPORT/labels"  "$SPLIT/labels"
cp    "$EXPORT/classes.txt" "$SPLIT/classes.txt"
```

(Once validation passes you can delete `images_raw_backup/`.)

## 7. Repeat for test

Second project (`SIGNIFY gestures — test`), import from
`data/detr/test/images/`, same labeling config XML, same export format,
place into `data/detr/test/`.

## 8. Validate

```bash
cd backend/ml/detr_gesture
python validate_dataset.py --split train
python validate_dataset.py --split test
```

Both must print `RESULT: OK` before training.

## Warnings

- **Do not mix train and test images** — separate projects, separate
  exports, separate folders. A test image that leaks into train makes
  every evaluation number a lie.
- **Keep class order identical everywhere** — `classes.json` is the one
  source of truth; generate the labeling config from it and let the
  validator check `classes.txt` on the way back.
- **Delete bad/blurry images before labeling**, not after.
- **Do not label the whole person** — the sign is the hand(s).
- **Do not commit datasets to Git** — `data/` is git-ignored because the
  images contain faces. Keep it that way.
