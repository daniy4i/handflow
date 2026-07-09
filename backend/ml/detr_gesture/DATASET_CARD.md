# DETR Gesture Dataset Card

Use this file for each dataset snapshot used to train or evaluate the
Enhanced Gesture Engine. Fill it in before quoting any model result.

## Dataset Snapshot

- Dataset version:
- Date collected:
- Collector:
- Data root:
- Intended model/run:

## Gesture Scope

Shippable target classes:

- `hello`
- `thank_you`
- `i_love_you`

Optional/experimental classes:

- `stop`
- `good`
- `okay`

## Collection Summary

| Split | Images | Notes |
|---|---:|---|
| train |  |  |
| test |  |  |
| negative |  | Images only, no labels |

## Per-Class Support

| Class | Train images | Test images | Shipping target? |
|---|---:|---:|---|
| hello |  |  | yes |
| thank_you |  |  | yes |
| i_love_you |  |  | yes |
| stop |  |  | optional |
| good |  |  | optional |
| okay |  |  | optional |

Minimums before shipping a class:

- Train: at least 60 images.
- Test: at least 20 images.
- Evaluation must pass per-class precision/recall and negative false-positive gates.

## Negative Split

| Negative category | Images |
|---|---:|
| no_hand |  |
| random_hand_movement |  |
| face_only |  |
| object_in_hand |  |
| bad_lighting |  |
| background_clutter |  |
| open_palm_not_signing |  |
| phone_in_hand |  |
| typing_keyboard |  |
| hand_resting |  |

Minimum: at least 20 images per negative category. Negative images must
not have label files.

## Recording Diversity

- Recording sessions:
- Signer aliases:
- Backgrounds:
- Lighting conditions:
- Camera distances:
- Hands used:
- Clothing variation:

Minimum target:

- At least 3 recording sessions.
- At least 2 backgrounds.
- At least 2 lighting conditions.
- Left-hand and right-hand examples where applicable.
- Different clothing across at least one session.
- Close and far camera distances.

## Metadata Completeness

Required fields in `metadata.jsonl`:

- `session_id`
- `signer_id_alias`
- `lighting`
- `background`
- `camera_distance`
- `hand_used`
- `clothing_note`

Known missing or inconsistent metadata:

- 

## Labeling Notes

- Labeling tool/export:
- Label format:
- Class order source:
- Ambiguous or dropped samples:
- Quality-control pass completed by:

## Validation Commands

```bash
python validate_dataset.py --split train
python validate_dataset.py --split test
python validate_dataset.py --split negative
```

Validation warnings to resolve or justify:

- 

## Evaluation Summary

- Checkpoint:
- Evaluation run dir:
- Recommended threshold:
- Negative false-positive rate:
- Classes safe to ship:
- Classes still experimental:

## Limitations

Be explicit. Examples:

- Only one signer.
- Limited backgrounds.
- Poor low-light coverage.
- Too few left-hand examples.
- Negative split does not cover real interview/meeting environments.

## Decision

- [ ] Research only
- [ ] Demo only
- [ ] Candidate for guarded opt-in
- [ ] Ready to enable behind feature flags

Rationale:

- 
