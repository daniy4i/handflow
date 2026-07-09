# HANDFLOW Case Study

Real-time ASL fingerspelling and gesture recognition, reconstructed into readable English with AI.

> Status: portfolio/MVP project. HANDFLOW is not a certified interpreter, not a medical or emergency communication device, and does not claim full ASL fluency. It is a technical prototype that explores real-time hand landmark recognition, sentence construction, privacy-aware AI polish, and accessible product design.

## Product Overview

HANDFLOW is a browser-based ASL-to-text translation workspace. A user signs in front of a webcam, the browser extracts hand landmarks, the backend classifies fingerspelled letters or a small set of explicit gesture words, and the frontend builds a transcript. An optional AI polish layer converts raw ASL-order text into concise natural English.

The product is designed around a practical constraint: live recognition is noisy. Instead of pretending the model is perfect, HANDFLOW separates the recognition pipeline into clear modes, exposes confidence and metrics, supports undo/editing, and includes a Demo Mode that is clearly labeled as simulated input for reliable presentations.

## Portfolio Project Summary

HANDFLOW is a real-time ASL fingerspelling-to-text MVP. The primary
pipeline combines browser-side MediaPipe landmarks, a FastAPI WebSocket
backend, and a PyTorch classifier for letter recognition. The product
adds a sentence builder, AI polish, authenticated saved sessions, and a
privacy-first architecture where the default live modes send landmarks
instead of raw video.

The project also includes an evaluation-gated DETR Enhanced Gesture
Engine for whole-sign frame detection. That subsystem is implemented but
disabled by default. Proxy negative data validates the evaluation
pipeline, but production DETR remains blocked until real webcam negatives
or a credible external negative dataset passes the false-positive gates.

## Demo Script

1. Open the landing page and describe HANDFLOW as a fingerspelling-to-text
   MVP, not a full-ASL interpreter.
2. Open the app and switch to Demo Mode.
3. Play `YESTERDAY I GO STORE BUY FOOD`.
4. Run AI polish to show ASL-order input becoming readable English.
5. Switch to Live Mode.
6. Show Spelling Mode with the live hand skeleton and landmark-only
   recognition path.
7. Show default Gesture Mode as the conservative landmark/rule gesture
   path.
8. Explain that DETR Enhanced Engine is implemented but disabled pending
   real-world negative evaluation; `thank_you` is only a local/demo
   experimental candidate.

## Problem

ASL has different grammar from English, and a raw stream of detected signs is often not readable as a final sentence. Even with accurate letter recognition, a system still needs to solve:

- temporal smoothing so letters do not flicker frame to frame
- word construction from held letters
- gesture confirmation without accidental false positives
- ASL-order sentence reconstruction
- privacy controls around webcam data and AI provider use
- graceful failure when models, keys, networks, or databases are unavailable

The core product question: can a browser-based system turn noisy real-time hand input into an understandable text transcript while remaining honest about uncertainty?

## Target Users

- ASL learners practicing fingerspelling and common phrases
- hearing people who need a lightweight ASL interaction aid
- educators demonstrating ASL grammar and assistive AI concepts
- accessibility product teams exploring communication workflows
- technical reviewers evaluating real-time ML/full-stack architecture

## Why This Matters

Many AI demos skip the messy middle between model output and user trust. HANDFLOW focuses on that middle: confidence, confirmation, correction, fallback, privacy, and explainability. The work is not just model inference; it is productizing an uncertain model in a way a real user can understand.

This is especially important in accessibility-adjacent software, where overstating capability can be harmful. HANDFLOW is intentionally framed as a prototype for fingerspelling, a small gesture set, and AI-assisted sentence polish, not a replacement for interpreters or certified accessibility tooling.

## Core Architecture

```text
Browser
  |
  | MediaPipe Hands extracts 21 hand landmarks
  v
Next.js frontend
  |
  | WebSocket frames: landmarks + recognition mode
  v
FastAPI backend
  |
  | Spelling Mode -> PyTorch HandFlowNet letter classifier
  | Gesture Mode  -> strict gesture rules for a small reliable set
  v
Frontend word builder
  |
  | confirmed letters / gesture words / quick phrases
  v
Raw ASL-order transcript
  |
  | optional AI polish via selected provider
  v
Natural English text
```

## Hybrid Recognition Architecture

HANDFLOW is intentionally hybrid. The product does not bet everything on
one recognition technique because each technique has a different accuracy,
latency, privacy, and failure profile.

### 1. Landmark-Based Fingerspelling

Spelling Mode is the safest live path. MediaPipe Hands runs in the
browser and extracts 21 3D landmarks per hand. The frontend sends those
numeric landmarks over WebSocket, not raw video. The backend normalizes
the landmark vector and runs the PyTorch `HandFlowNet` classifier to
predict one fingerspelled letter at a time.

This path is designed for ASL fingerspelling and short spelled words. It
does not attempt continuous full-ASL interpretation.

### 2. Rule-Based Gesture Recognition

Default Gesture Mode uses deterministic landmark geometry rules for a
small set of explicit whole-word gestures. This mode is deliberately
conservative: a few reliable signs are more useful than a broad set that
fires accidentally.

Gesture rules are separated from spelling so they cannot override letter
classification. Earlier prototypes let gesture rules run first, which
made spelling feel broken. The current mode boundary is a product and
architecture decision, not just a UI toggle.

### 3. Optional DETR Enhanced Gesture Engine

HANDFLOW also includes an optional DETR-style Enhanced Gesture Engine
for gesture detection from camera frames. It is inspired by Nick
Renotte's SignDETR workflow, trained from disclosed sandbox data,
and guarded behind backend flags plus explicit frontend opt-in.

DETR is optional for three reasons:

- **Frames have a different privacy profile than landmarks.** Landmark
  mode sends numeric hand coordinates. DETR frame inference sends
  individual camera frames to the backend after opt-in, so it requires a
  separate privacy notice and cannot be silently enabled.
- **False positives are dangerous.** A gesture engine that inserts words
  into a transcript when nobody is signing damages trust faster than a
  smaller system that admits uncertainty.
- **Evaluation must pass before exposure.** The backend only reports DETR
  as available when both feature flags are enabled, the exported bundle
  exists, the class-map sidecar exists, and an evaluation report exists.
  Even then, outputs are filtered to the evaluation report's
  `classes_safe_to_ship` allowlist.

### 4. recognitionFusion as the Decision Layer

All recognition sources normalize into the same decision layer before a
word can reach the transcript. `recognitionFusion.ts` handles mode
validity, source priority, confidence thresholds, hold timing, cooldowns,
neutral resets, and DETR gating. `sentenceBuilder` stays source-agnostic:
it receives confirmed events, not raw model guesses.

That separation keeps the product explainable. Landmark letters,
rule-based gestures, DETR detections, quick phrases, and demo-scripted
events can share the same sentence-building logic without letting any
engine write directly into the transcript.

## Frontend Stack

- Next.js App Router with TypeScript
- Tailwind CSS-style utility classes for dark product UI
- MediaPipe Hands in the browser for hand landmark extraction
- WebSocket client for real-time prediction loop
- Clerk for optional authentication and saved sessions
- Local storage for non-secret UI preferences and browser-owned provider settings
- Vitest for high-risk frontend logic tests

Key frontend modules:

- `HandTracker`: webcam, canvas overlay, MediaPipe landmarks
- `useHandFlowWebSocket`: live backend connection and reconnect logic
- `LetterStabilizer` / `GestureStabilizer`: temporal smoothing
- `recognitionFusion`: single decision layer before confirmed sentence events
- `sentenceBuilder`: source-agnostic sentence state machine
- `useAIPolish`: provider-routed AI polish calls
- `DemoModePanel`: reliable, clearly labeled product demo path

## Backend Stack

- FastAPI
- WebSockets
- PyTorch inference
- PostgreSQL via SQLAlchemy async sessions
- Alembic migrations
- Docker deployment
- Railway deployment target
- SlowAPI rate limiting for AI-heavy HTTP endpoints
- Pydantic validation for malformed request protection

## ML Pipeline

The current classifier focuses on ASL alphabet/fingerspelling using hand landmark features rather than raw image frames.

Pipeline:

1. Download ASL alphabet image data.
2. Use MediaPipe Hands to extract 21 landmarks.
3. Normalize landmarks by wrist-relative position and scale.
4. Train `HandFlowNet`, a compact PyTorch MLP over 63 landmark features.
5. Save model checkpoint, label encoder, scaler, and calibration metadata.
6. Load artifacts once at backend startup for WebSocket inference.

Current scope:

- Letters are recognized one at a time.
- A small curated set of gestures is recognized separately in Gesture Mode.
- Full continuous ASL recognition is not implemented.

### DETR Gesture Experiment

HANDFLOW also includes an optional DETR-style Enhanced Gesture Engine in
the training sandbox, inspired by Nick Renotte's SignDETR workflow and
kept behind guarded feature flags. A July 8, 2026 evaluation trained
`runs/train_20260708_225147/best.pt` for 80 epochs on a disclosed
sandbox positive dataset following the narrow SignDETR-style collection pattern:
100 train images and 15 test images.

At the report's recommended confidence threshold of 0.60, the positive
test split measured:

- `hello`: 7/7 true positives, precision 1.000, recall 1.000
- `thank_you`: 5/5 true positives, precision 1.000, recall 1.000
- `i_love_you`: 3/3 true positives, precision 1.000, recall 1.000
- `stop`, `good`, `okay`: zero test support, experimental/unmeasured

Batch-1 inference on Apple-silicon MPS measured median 39.4 ms and p95
60.0 ms on the earlier positive-only evaluation. A later proxy-negative
evaluation added 200 synthetic/proxy negatives across no-hand,
object-in-hand, bad-lighting, clutter, phone, keyboard, face-only,
resting-hand, open-palm, and random-motion categories. At the
recommended 0.80 threshold, the proxy false-positive rate was 3.0%
(6/200), but production readiness still **failed** because proxy
negatives are not real-world webcam validation.

At that stricter threshold, `thank_you` was the only local/demo
experimental candidate. `hello` recall fell to 0.43, `i_love_you` recall
fell to 0.67, and `stop`, `good`, and `okay` still had no test support.
Safe exposed production DETR gestures are therefore **none**. DETR stays
disabled by default until real negative data or a credible external
negative dataset passes the ship gates.

## What I Learned From SignDETR

Nick Renotte's SignDETR project was useful as an architectural reference
for thinking about gesture detection as an object-detection problem:
capture images, label hand/gesture boxes, train a detector, and evaluate
per-class precision/recall instead of treating every frame as a simple
classification problem.

What HANDFLOW adopted:

- the idea of a DETR-style gesture detector for whole-sign recognition
- a data collection / annotation / train / evaluate workflow
- explicit per-class ship gates instead of one averaged accuracy number
- separation between experimental training code and production runtime

What HANDFLOW did **not** claim:

- Nick Renotte does not endorse HANDFLOW/SIGNIFY.
- SignDETR pretrained weights are not represented as HANDFLOW weights.
- The DETR experiment is not evidence of full ASL translation.
- Narrow positive-set performance is not the same as real-world readiness.

The practical lesson was that model architecture is only one part of the
problem. Dataset coverage, negative examples, privacy design, product
gating, and honest UI claims matter just as much.

## Real-Time Inference Flow

HANDFLOW uses explicit modes to avoid one recognition system overriding another:

- Spelling Mode: always runs the letter classifier. Gesture rules are skipped.
- Gesture Mode: runs strict whole-word gesture detection. Letter spelling pauses.

This was a major design correction. Earlier prototypes let gesture rules fire before letter classification, which caused false positives and blocked spelling. The current mode boundary is tested on both frontend and backend.

Frame response shape:

```json
{
  "prediction": "A",
  "type": "letter",
  "confidence": 0.94,
  "top3": [{"label": "A", "conf": 0.94}],
  "inference_ms": 4.2,
  "frame_id": 128,
  "total_frames": 128,
  "ws_latency_ms": 12.5,
  "mode": "spelling"
}
```

The frontend does not immediately commit predictions. It requires stable hold time, confidence thresholds, cooldowns, and user-correctable sentence state.

## AI Sentence Polishing Flow

Raw recognition output often looks like ASL gloss:

```text
YESTERDAY I GO STORE BUY FOOD
```

AI polish converts it into natural English:

```text
Yesterday I went to the store to buy food.
```

Supported provider routes:

- Groq default: backend uses project `GROQ_API_KEY`
- User Groq key: browser stores key, backend uses it only for the selected request
- Gemini: browser stores key, backend uses it only for the selected request
- Anthropic: browser stores key, backend uses it only for the selected request
- Ollama: browser calls `http://localhost:11434` directly on the user's machine

Prompt rules:

- convert ASL gloss/order into natural English
- preserve meaning
- do not add facts
- do not over-explain
- handle incomplete input gracefully
- keep tone neutral and concise

Example test inputs:

- `YESTERDAY I GO STORE BUY FOOD`
- `I NOT UNDERSTAND`
- `TOMORROW MEETING YOU COME?`
- `STORE WHERE?`
- `ME NAME DANIYAL`
- `THANK YOU HELP ME`
- `I FINISH WORK`
- `SHE NOT COME TODAY`

## Privacy Design

HANDFLOW is designed so the most sensitive data stays local where possible:

- In Spelling Mode and default Gesture Mode, webcam video is not uploaded.
- MediaPipe runs in the browser.
- The backend receives numeric hand landmarks, not video frames.
- Optional DETR frame inference has a separate privacy profile: it sends
  individual frames to the backend only after explicit user opt-in, and
  those frames are processed in memory for one prediction.
- AI polish sends only the built text sentence, not video or landmarks.
- User provider keys are stored in the browser and are not persisted on the server.
- Ollama mode bypasses the backend entirely and calls the user's local model directly.
- Saved sessions require Clerk authentication and are scoped to the verified user id.

## Challenges

### Gesture False Positives

Open-hand and bent-finger gestures were initially too ambiguous. Several gestures were removed in favor of a smaller set of reliable gestures. The system now prioritizes six clear gestures over a larger but noisy vocabulary.

### Letter/Gesture Interference

The first architecture allowed gesture rules to override letter spelling. That made spelling feel broken. The fix was an explicit Spelling Mode vs. Gesture Mode boundary, with tests ensuring each path stays isolated.

### Temporal Smoothing

Frame-level predictions are unstable. The product uses hold thresholds, confidence floors, cooldowns, and regression tests for confidence dips so letters do not reset unnecessarily.

### ASL Grammar Reconstruction

ASL does not map word-for-word to English. The polish prompt includes ASL grammar constraints such as topic-comment order, omitted articles, omitted "to be" verbs, time-first structure, WH-question placement, and negation.

### Deployment Reality

The backend must support WebSockets, PyTorch artifacts, CORS, Postgres, Docker, migrations, and environment validation. The deployment docs explicitly cover Vercel, Railway, Postgres, Clerk, AI keys, and WebSocket URLs.

### DETR Evaluation Reality

The DETR experiment produced promising narrow-set results for
`hello`, `thank_you`, and `i_love_you` on narrow positive data, but that
was not enough to enable it. I added a synthetic/proxy negative split so
the evaluation pipeline can exercise no-hand, object-in-hand, bad
lighting, clutter, phone, keyboard, face-only, resting-hand, open-palm,
and random-motion categories end to end. That proxy run measured
false-positive behavior and proved the reporting path works, but it is
not proof of real-world webcam safety. The report intentionally blocks
production readiness when the negative split is proxy-only. This is why
production DETR exposes no gestures today; any future exposure must pass
real negative evaluation, strict flags, and per-class allowlists.

## What Works Today

- Live webcam hand tracking with MediaPipe
- WebSocket landmark streaming
- PyTorch letter classification from hand landmarks
- Explicit Spelling Mode and Gesture Mode
- Stabilized letter and gesture confirmation
- `recognitionFusion` as the single decision layer before sentence events
- Word builder with undo, clear, add-word, quick phrases, and sentence limit
- AI polish through Groq, Gemini, Anthropic, and Ollama routes
- Session persistence for authenticated users
- History drawer with session detail view
- Demo Mode for reliable product walkthroughs
- Guarded optional DETR path implemented behind feature flags, artifacts,
  evaluation reports, and per-class allowlists; currently disabled for
  production because real negative validation has not passed
- Docker backend build
- Vercel/Railway deployment documentation
- Focused regression test suite

## What Is Still Experimental

- The letter classifier can confuse visually similar handshapes in uncontrolled lighting or camera angles.
- Gesture recognition intentionally covers only a small reliable set.
- DETR Enhanced Gesture Engine is not production-ready because negative
  false-positive behavior still needs real webcam negatives or a credible
  external negative dataset.
- The proxy negative dataset validates the evaluation pipeline, but it
  does not prove real-world false-positive safety.
- DETR results currently cover a narrow SignDETR-style positive dataset, not a diverse real-world signer population.
- Safe exposed production DETR gestures are currently none;
  `thank_you` is only a local/demo experimental candidate, while
  `hello`, `i_love_you`, `stop`, `good`, and `okay` remain blocked or
  unmeasured.
- This is not continuous full-ASL translation.
- Facial expressions, body movement, and two-handed grammar are not fully modeled.
- AI polish is probabilistic and can occasionally infer incorrectly, though prompts and local fallbacks try to constrain it.
- WebSocket origin enforcement is documented as a known production limitation.

## Roadmap

Short term:

- Improve model calibration and per-letter confusion handling.
- Add a larger validation set from live webcam data.
- Collect negative examples for DETR: no hand, face-only, object-in-hand, open palm not signing, bad lighting, background clutter, typing, hand resting, and natural non-sign hand movement.
- Replace proxy negatives with real webcam negatives or a credible external non-sign dataset before considering DETR production enablement.
- Re-run DETR evaluation with negative false-positive reporting.
- Keep enabling only gestures that pass per-class ship gates.
- Add explicit user correction feedback loop for retraining.
- Add WebSocket origin allowlist.
- Add Redis-backed rate limiting for multi-instance backend deployments.

Medium term:

- Expand gesture vocabulary only when gestures are visually distinct and testable.
- Collect non-Renotte real-world data across multiple sessions, backgrounds, lighting conditions, distances, clothing, and hand dominance.
- Add per-session export.
- Add phrase-level ASL examples and guided learning mode.
- Improve local model prompts for smaller Ollama models.
- Add production observability around inference latency and provider failures.

Long term:

- Explore sequence models for multi-letter/word context.
- Add two-hand and movement-aware features.
- Re-run DETR evaluation after every dataset expansion and expose only shippable gestures.
- Support richer ASL grammar markers.
- Partner with fluent ASL users/interpreters for evaluation and product feedback.

## Screenshots

Generated automatically via `frontend/scripts/take_screenshots.js` (Playwright) —
run `npm run screenshots` from `frontend/` with the dev server already running
at `localhost:3000`, and these three land in `docs/screenshots/`:

```text
docs/screenshots/01-landing.png
docs/screenshots/02-demo-mode.png
docs/screenshots/03-ai-polish.png
```

Captions:

- Landing page: hero copy, the animated (CSS-only) mini-preview, and the honest capability cards
- Demo Mode: a scripted phrase playing letter-by-letter through the same word/sentence builder Live Mode uses
- AI Polish: the real Groq API call result on the completed demo phrase

Two screenshots from the original 5-image plan aren't automated yet and need
manual capture against a real webcam session:

- Gesture Mode: explicit whole-word gesture recognition with confirmation state
- History: authenticated saved sessions with raw and polished transcripts, including the share-link button

## Demo Instructions

Local demo:

```bash
cd backend
source venv/bin/activate
./run.sh

cd ../frontend
npm run dev
```

Open:

- Frontend: `http://localhost:3000`
- Demo Mode: `http://localhost:3000/demo`
- Backend health: `http://localhost:8000/health`

Recommended demo path:

1. Open Demo Mode to show the complete product flow reliably.
2. Play `YESTERDAY I GO STORE BUY FOOD`.
3. Click AI polish and show the before/after.
4. Switch to Live Mode to show real webcam hand tracking.
5. Explain that Live Mode is the real model and Demo Mode is intentionally labeled simulated input.

## Deployment Links

Replace these placeholders when deployed:

- Live app: `https://your-vercel-app.vercel.app`
- Backend health: `https://your-railway-backend.up.railway.app/health`
- GitHub repo: `https://github.com/<username>/handflow`
- Demo video: `https://...`

## Technical Lessons Learned

- Real-time ML product quality is mostly about stabilization, UX feedback, and correction paths, not just model accuracy.
- Smaller, reliable gesture vocabularies are better than broad but ambiguous gesture sets.
- Mode boundaries matter. A clever fallback can become a bug if it runs at the wrong priority.
- ASL-to-English reconstruction requires grammar-aware prompting, not generic "make this sentence better" prompting.
- Privacy architecture should be visible in the product: users should understand what leaves the browser and why.
- Deployment readiness is part of product quality: CORS, WebSocket URLs, model artifacts, migrations, and env validation all need tests/docs.

## Resume Bullet Points

- Built HANDFLOW, a real-time ASL fingerspelling-to-text web app using Next.js, FastAPI WebSockets, MediaPipe Hands, PyTorch, PostgreSQL, and Docker.
- Designed a hybrid recognition architecture combining landmark-based fingerspelling, rule-based gesture recognition, and an optional DETR Enhanced Gesture Engine gated by privacy consent and evaluation results.
- Designed a privacy-aware AI polish layer with Groq, Gemini, Anthropic, and local Ollama provider routing, including ASL grammar-aware prompts and graceful fallback behavior.
- Implemented temporal smoothing and explicit recognition modes to separate letter classification from gesture detection, reducing false positives and improving user control.
- Built authenticated session persistence with Clerk, PostgreSQL, SQLAlchemy async sessions, Alembic migrations, and ownership tests preventing cross-user access.
- Added deployment-ready Vercel/Railway configuration, Docker model-artifact checks, health checks, environment validation, and a focused frontend/backend regression test suite.

## LinkedIn Post Draft

I built HANDFLOW, a real-time ASL fingerspelling-to-text translator prototype.

The interesting part was not just training a classifier. It was turning noisy real-time predictions into a product experience a user can actually trust:

- MediaPipe Hands extracts landmarks in the browser
- FastAPI + WebSockets stream predictions from a PyTorch classifier
- Stabilizers confirm letters/gestures only after a steady hold
- A word builder handles undo, correction, quick phrases, and session history
- AI polish reconstructs ASL-order text into natural English using Groq, Gemini, Anthropic, or local Ollama
- Demo Mode is clearly labeled simulated input, so the product can be shown reliably without pretending the model is perfect

I was careful not to claim full ASL translation. HANDFLOW currently focuses on fingerspelling, a small gesture set, and ASL-aware sentence reconstruction. The bigger lesson was how much of applied AI is product engineering: confidence, fallbacks, privacy, testing, deployment, and honest UX.

Stack: Next.js, TypeScript, MediaPipe, FastAPI, WebSockets, PyTorch, PostgreSQL, Clerk, Docker, Railway, Vercel.

## 30-Second Interview Explanation

HANDFLOW is a real-time ASL fingerspelling-to-text prototype. The main live path uses MediaPipe hand landmarks, a FastAPI WebSocket backend, and a PyTorch classifier for letters, with a separate conservative Gesture Mode for a small set of whole-word signs. I also built an optional DETR Enhanced Gesture Engine inspired by SignDETR, but it stays gated behind explicit privacy opt-in and evaluation allowlists because raw frames and false positives have different risks than landmarks. The product is honest about scope: it is not full ASL fluency, but it demonstrates real-time ML, hybrid recognition architecture, uncertainty-aware UX, AI sentence polish, session persistence, and deployment-ready full-stack engineering.

## 2-Minute Technical Explanation

HANDFLOW is built as a real-time full-stack ML application with a hybrid recognition architecture. On the frontend, Next.js runs MediaPipe Hands in the browser and extracts 21 hand landmarks per hand. Those landmarks are sent over WebSocket to a FastAPI backend. In Spelling Mode, the backend uses a PyTorch model called HandFlowNet to classify a 63-feature landmark vector into ASL letters. In default Gesture Mode, it uses strict rule-based landmark geometry for a small set of reliable whole-word gestures. That explicit mode boundary was important because an earlier version let gesture rules override spelling, which caused false positives.

The frontend does not commit every prediction immediately. It has temporal stabilizers for letters and gestures, confidence thresholds, hold progress, cooldowns, undo, manual add-word, and sentence confidence. This turns noisy frame-level predictions into a user-controllable transcript.

I also built an optional DETR Enhanced Gesture Engine inspired by Nick Renotte's SignDETR workflow. That path is intentionally separate from the default landmark pipeline because it sends camera frames, not just landmarks, and therefore has a different privacy profile. The backend exposes it only if both feature flags are enabled, the evaluated model bundle and report exist, and the output class is on the evaluation allowlist. In the current evaluation, proxy negatives show the negative-scoring pipeline works, but production readiness still fails because proxy/synthetic negatives do not measure real-world false positives.

All recognition sources feed into `recognitionFusion.ts`, which is the single decision layer before sentence events. It validates mode, source, confidence, hold duration, cooldown, and DETR gating. The sentence builder is source-agnostic; it receives confirmed events rather than raw model outputs.

For sentence reconstruction, the raw transcript is often ASL-order text such as `YESTERDAY I GO STORE BUY FOOD`. The polish layer uses an ASL grammar-aware prompt that tells the model to preserve meaning, avoid invented facts, handle omitted articles and "to be" verbs, account for time-first structure, and keep the output concise. Provider routing supports a backend Groq default key, user-supplied Groq/Gemini/Anthropic keys, and local Ollama called directly from the browser.

The backend includes PostgreSQL session persistence with Clerk-authenticated ownership checks, Alembic migrations, health checks, rate limiting, malformed request handling, and Docker/Railway deployment config. The frontend is deployable on Vercel and includes Demo Mode so the product can be shown reliably while clearly labeling simulated input. The project is honest about limitations: it is fingerspelling plus a small gesture vocabulary, not certified full-ASL interpretation.
