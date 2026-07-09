# HANDFLOW

HANDFLOW is a real-time ASL fingerspelling-to-text MVP. Users sign into
a webcam, the browser captures hand landmarks, the backend recognizes
letters or a small guarded gesture set, and an optional AI polish layer
turns signed sentence fragments into natural English.

HANDFLOW is a portfolio/MVP project focused on real-time fingerspelling,
a small reliable gesture set, and ASL-aware sentence reconstruction. It
does **not** claim full ASL fluency, medical-grade reliability, or
certified accessibility compliance.

## Portfolio Case Study

For the product narrative, architecture breakdown, roadmap, resume bullets,
LinkedIn draft, and interview explanations, see [CASE_STUDY.md](CASE_STUDY.md).

Quick summary:

- Real-time hand landmark pipeline using MediaPipe, WebSockets, and PyTorch.
- Explicit Spelling Mode and Gesture Mode to avoid recognition systems overriding each other.
- AI sentence polish with Groq, Gemini, Anthropic, and local Ollama support.
- Privacy-first design: no webcam video upload, Ollama local mode, authenticated saved sessions.
- Deployment-ready Vercel/Railway/PostgreSQL setup with Docker, health checks, migrations, and tests.
- Evaluation-gated DETR subsystem implemented but disabled by default.

## Project Summary

HANDFLOW is a portfolio-ready real-time ASL fingerspelling-to-text MVP.
The primary live path uses MediaPipe hand landmarks in the browser, a
FastAPI WebSocket backend, and a PyTorch classifier to recognize
fingerspelled letters. The frontend turns confirmed letters and a small
default gesture vocabulary into a sentence builder, then lets the user
run AI polish to convert ASL-order fragments into readable English.

The architecture is privacy-first: Spelling Mode and default Gesture Mode
send landmarks, not raw video, and user-owned AI keys stay browser-owned.
An optional DETR Enhanced Gesture Engine exists for whole-sign frame
detection, but it is evaluation-gated, disabled by default, and not
production-ready. Proxy negative data validates the evaluation pipeline
only; real webcam negatives or a credible external negative dataset are
required before any production DETR enablement.

## Demo Script

1. Open the landing page and frame HANDFLOW as a fingerspelling-to-text
   MVP, not full ASL translation.
2. Open `/translate` or `/demo` and switch to **Demo Mode**.
3. Select and play `YESTERDAY I GO STORE BUY FOOD`.
4. Run AI polish and show the raw ASL-order sentence beside the polished
   English output.
5. Switch back to **Live Mode**.
6. Show **Spelling Mode** with the live camera, MediaPipe hand skeleton,
   and landmark-only recognition.
7. Switch to default **Gesture Mode** and explain that it uses conservative
   landmark/rule logic for a small set of reliable gestures.
8. Explain that the DETR Enhanced Gesture Engine is implemented, but it is
   disabled pending real-world negative evaluation; `thank_you` is only a
   local/demo experimental candidate, not a production-safe gesture.

## Stack

- Frontend: Next.js 14+, TypeScript, Tailwind CSS, Clerk auth, MediaPipe Hands, lucide-react, sonner
- Backend: FastAPI, WebSockets, PyTorch, MediaPipe, OpenCV, PostgreSQL
- AI polish: Groq default, user-provided Groq/Gemini/Anthropic keys, or local Ollama
- Deployment: Vercel for `frontend/`, Railway with Docker for `backend/`

## SignDETR-Inspired Enhanced Gesture Detection (hybrid architecture)

HANDFLOW (also referred to as SIGNIFY in project docs) optionally adapts
DETR-based gesture detection ideas from Nick Renotte's
[SignDETR](https://github.com/nicknochnack/SignDETR) (MIT License). The
hybrid recognition architecture, stated honestly:

- **Spelling Mode** — MediaPipe hand landmarks only, classified by the
  existing landmark model. No video frame ever leaves the browser in
  this mode, regardless of any setting.
- **Gesture Mode (default)** — the existing rule-based gesture logic on
  landmarks. Same privacy story as Spelling Mode.
- **Gesture Mode + Enhanced Gesture Engine (optional, off by default)** —
  a DETR-style detector served by `backend/recognition/` from a bundle
  exported out of the training sandbox. Doubly gated: the server
  operator must set `ENABLE_DETR_GESTURE_ENGINE=true` AND
  `ENABLE_FRAME_INFERENCE=true` (both default false), and each user must
  explicitly enable it in-app after a privacy notice. While enabled, it
  sends individual camera frames to the backend, which processes each in
  memory for one prediction — never logged, never stored (see
  `/privacy`).
- **Demo Mode** — fully simulated, always labeled as simulated, and
  isolated from every live engine.
- Predictions from **all** engines pass through one normalized fusion
  layer (`frontend/src/lib/recognitionFusion.ts`): mode validation,
  confidence threshold, hold duration, cooldown, neutral reset. Only
  confirmed events reach the sentence builder; no engine writes to it
  directly.
- Training, labeling, and evaluation tooling lives in
  `backend/ml/detr_gesture/` (image collection, Label Studio workflow,
  training, and a gated ship/no-ship evaluation report). Datasets and
  checkpoints are machine-local and git-ignored. The production runtime
  imports only that sandbox's model/config modules — the camera scripts
  and training tools never run in the app.
- Nick Renotte does not endorse HANDFLOW/SIGNIFY unless explicitly
  stated. SignDETR's pretrained weights are third-party assets, are not
  included or redistributed here, and must never be represented as
  original HANDFLOW/SIGNIFY weights — any DETR checkpoint used is
  trained from scratch on disclosed sandbox data.
- Full attribution: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
  Sandbox instructions: `backend/ml/detr_gesture/README.md`.

### Evaluation results (2026-07-08) — guarded DETR availability

Trained 80 epochs on disclosed DETR sandbox data
(100 train / 15 test images). A synthetic/proxy negative split now exists
only to verify that negative evaluation wiring works end to end. It is
not real-world webcam validation. These numbers describe only this small
positive test set plus synthetic negatives, **not** general-population
performance.

Best checkpoint: `backend/ml/detr_gesture/runs/train_20260708_225147/best.pt`
(epoch 75, best validation loss `1.0586`). Per-class results below are
from `runs/eval_20260708_230435/report.json` at the recommended
confidence threshold of **0.60** (IoU ≥ 0.5):

| Gesture | Support | Precision | Recall | F1 | Verdict |
|---|---|---|---|---|---|
| hello | 7 | 1.000 | 1.000 | 1.000 | positive split pass only |
| thank_you | 5 | 1.000 | 1.000 | 1.000 | positive split pass only |
| i_love_you | 3 | 1.000 | 1.000 | 1.000 | positive split pass only |
| stop / good / okay | 0 | — | — | — | **experimental** (no labeled data — unmeasured) |

Inference latency (batch 1, Apple-silicon MPS): median **39.4 ms**, p95
**60.0 ms**.

**Full production readiness: FAIL.** The proxy negative run
(`runs/eval_proxy_negatives_20260708/report.json`) measured a 3.0%
false-positive image rate at the recommended 0.80 threshold, but the
negative split is entirely `source=proxy_generated`. The report therefore
blocks production readiness because real-world false-positive behavior is
still unmeasured. At that threshold, `thank_you` passed the per-class
positive gates on the tiny test set; `hello` and `i_love_you` remained
experimental because recall was below the ship gate. `stop`, `good`, and
`okay` have no labeled test support and stay hidden. DETR remains disabled
by default and must not be enabled from proxy results alone. To move
toward enabling: collect real webcam negatives or use a credible external
non-sign negative dataset, expand real gesture examples, re-run
`evaluate.py` + `evaluation_report.py`, and expose only classes that pass.

### Proxy Negative Evaluation

The proxy negative dataset exists so the engineering pipeline can be
tested without a manual webcam collection session. It was generated by
`backend/ml/detr_gesture/generate_proxy_negatives.py` into
`data/detr/negative/images` with 20 images per category and metadata rows
marked `source=proxy_generated`, `generated=true`, and
`limitation="synthetic/proxy negative image, not real-world webcam validation"`.

It can prove that the negative split is label-free, metadata categories
flow into `evaluate.py`, `evaluation_report.py` computes negative
false-positive rates, and proxy-only data blocks production readiness. It
cannot prove that DETR is safe on real camera frames, real backgrounds,
real users, real hands, lighting changes, or natural non-signing motion.
Real webcam negatives or a credible external negative dataset are still
required before production enablement.

## AI Provider Tiers

1. Default cloud polish: server-side Groq using the project API key.
2. User cloud keys: keys are stored only in the user's browser and sent only for the selected polish request. Groq/Gemini/Anthropic calls route through the backend because those provider APIs are not reliable browser-direct targets; the backend never stores user keys.
3. Local polish: Ollama on `localhost:11434`, called directly from the browser with model detection and local-only inference.

## Project Structure

```text
handflow/
├── frontend/
│   └── src/
│       ├── app/
│       ├── components/
│       ├── hooks/
│       └── lib/
├── backend/
│   ├── routers/
│   ├── model/
│   └── data/
└── README.md
```

## Demo Mode

Live ASL recognition depends on lighting, camera angle, webcam permissions,
network latency, and a model that is not perfect — none of which are
guaranteed to cooperate during a live presentation. **Demo Mode** exists so
the full product flow (recognition -> word building -> sentence building ->
AI polish -> transcript) can be shown reliably, without ever pretending the
model is better than it actually is.

### How to use it

On `/translate` or `/demo`, there's a **Live Mode / Demo Mode** toggle
directly under the header, always visible. Switching to Demo Mode:

- Releases the webcam (Live Mode's camera and WebSocket connection are torn
  down cleanly, not left running in the background) and shows a purple
  `DEMO MODE — simulated input, not live camera recognition` banner that
  stays on screen the entire time you're in it.
- Replaces the live video/recognition panel with a phrase picker of six
  scripted example sentences and playback controls.
- Switching back to Live Mode instantly restores the real webcam pipeline —
  Demo Mode never disables or degrades Live Mode's code path, it only adds
  a second, clearly separate one.

### What's simulated vs. what's real

| Stage | Demo Mode |
|---|---|
| Letter/gesture confirmation | **Simulated.** A scripted timer plays back each letter (or, for "I LOVE YOU," a single whole-word gesture) with a hold-progress animation, at a speed you control (Slow/Normal/Fast). |
| Word building, sentence building | **Real logic, scripted input.** The exact same state machine (`sentenceBuilder.ts`) that Live Mode uses — only the source of each confirmed letter is a script instead of the classifier. |
| AI polish | **Real.** Clicking "Run AI Polish" makes a genuine call to whichever provider is configured in AI Settings (Groq/Gemini/Anthropic/Ollama). If that call fails, Demo Mode shows the same honest failure state Live Mode does — it does not fake a polished result. |
| Save transcript | **Simulated.** Demo Mode never writes to the real `/api/sessions` endpoint — scripted demo data must never end up in a real user's saved history. The "Save transcript (demo)" button shows a local, clearly-labeled confirmation instead. |
| Copy transcript | Real — copies whatever text is currently on screen (polished if available, otherwise the simulated raw sentence) to the clipboard. |

The six scripted phrases:

1. `HELLO MY NAME DANIYAL`
2. `YESTERDAY I GO STORE BUY FOOD`
3. `I NOT UNDERSTAND`
4. `THANK YOU`
5. `I LOVE YOU` — modeled as a whole-word gesture confirmation, not spelled letter-by-letter, since that's how it's actually recognized in Live Mode's Gesture Mode.
6. `TOMORROW MEETING YOU COME?` — deliberately included as an honest edge case; AI polish sometimes doesn't infer the question mark from context as cleanly as the other five phrases. If you hit that in a live demo, say so — it's more credible than a suspiciously perfect run.

Click **Demo script** (top of the Demo Mode panel) for presenter talking
points per phrase — narration suggestions only, not shown to the audience.

**Reset demo** rewinds the current phrase back to the start and clears any
polish result. Picking a different phrase does the same automatically.

### What Demo Mode is not

It is not a way to make the product look more capable than it is. Every
simulated element is labeled as simulated, in the UI, at all times it's
visible — there is no code path where scripted output can be mistaken for
a live camera prediction. If you need to demonstrate the model's real,
current accuracy, use Live Mode.

## Final Known Limitations

- HANDFLOW is not full ASL translation; it focuses on fingerspelling, a
  small gesture vocabulary, and AI-assisted sentence reconstruction.
- HANDFLOW is not a certified interpreter, medical device, emergency
  communication tool, or accessibility-compliance product.
- Live recognition depends on lighting, camera angle, hand visibility,
  webcam quality, network behavior, and the limits of the current dataset.
- DETR Enhanced Gesture Engine remains disabled until real negative data
  or a credible external negative dataset passes the production gates.
- Proxy negatives are useful for pipeline validation, but they are not
  evidence of real-world false-positive safety.

## Local Setup

Create environment files from the examples:

```bash
cp frontend/.env.example frontend/.env.local
cp backend/.env.example backend/.env
```

Install and run the frontend:

```bash
cd frontend
npm install
npm run dev
```

Create the backend virtual environment with Python 3.11:

```bash
cd backend
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

## Testing

HANDFLOW does not chase 100% coverage. The test suite targets the surfaces
most likely to regress during product work:

- prediction smoothing (`letterStabilizer`, `gestureStabilizer`)
- word/sentence construction (`sentenceBuilder`)
- Gesture Mode vs. Spelling Mode boundaries
- WebSocket malformed payload handling and frame throttling
- AI provider routing and mocked provider failures
- session save/load/delete plus auth ownership checks
- environment variable validation
- Demo Mode scripts/playback
- backend malformed REST requests

Run the frontend unit tests:

```bash
cd frontend
npm test
npm run lint
npx tsc --noEmit
```

Run the backend tests:

```bash
cd backend
source venv/bin/activate
PYTHONPYCACHEPREFIX=/tmp/handflow-pycache python -m pytest
```

Useful focused commands:

```bash
cd backend
PYTHONPYCACHEPREFIX=/tmp/handflow-pycache python -m pytest tests/test_polish.py tests/test_sessions_auth.py tests/test_websocket_hardening.py tests/test_malformed_requests.py

cd frontend
npm test -- src/lib/letterStabilizer.test.ts src/lib/gestureStabilizer.test.ts src/lib/sentenceBuilder.test.ts src/lib/aiProviderRouting.test.ts
```

Manual browser compatibility smoke check for camera capture fallback:

1. Open `/demo` or `/translate`, open DevTools, and run:
   `window.__HANDFLOW_FORCE_RAF_CAPTURE__ = true`
2. Reload the page so `HandTracker` selects the fallback at startup.
3. Start the camera. FPS should rise above `0`, the canvas should update live,
   and backend/worker frame counts should increase normally.
4. Clear the override with `delete window.__HANDFLOW_FORCE_RAF_CAPTURE__` and
   reload to return to `requestVideoFrameCallback` on supported browsers.
