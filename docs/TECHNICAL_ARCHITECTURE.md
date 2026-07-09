# HANDFLOW Technical Architecture

HANDFLOW is a full-stack real-time ML application for ASL
fingerspelling-to-text. The architecture is intentionally hybrid: the
default live experience uses landmark-based recognition, while an
optional DETR subsystem exists as an evaluation-gated research path.

## High-Level Flow

```text
Browser camera
  |
  | MediaPipe Hands extracts 21 hand landmarks
  v
Next.js frontend
  |
  | WebSocket messages: landmarks + recognition mode
  v
FastAPI backend
  |
  | Spelling Mode -> PyTorch HandFlowNet classifier
  | Gesture Mode  -> conservative landmark/rule gestures
  v
Frontend recognition fusion
  |
  | confirmed letters / gestures / quick phrases
  v
Sentence builder
  |
  | raw ASL-order text
  v
AI polish
  |
  | natural English text
  v
Optional saved session
```

## Frontend

- Next.js App Router with TypeScript.
- MediaPipe Hands runs in the browser.
- `HandTracker` handles webcam, canvas overlay, and landmark extraction.
- `useHandFlowPipeline` coordinates live recognition state.
- `letterStabilizer` and `gestureStabilizer` smooth noisy predictions.
- `recognitionFusion` is the single decision layer before sentence
  events.
- `sentenceBuilder` turns confirmed letters, gestures, and quick phrases
  into editable raw text.
- Demo Mode provides reliable simulated playback while clearly labeling
  all simulated input.

## Backend

- FastAPI HTTP and WebSocket service.
- WebSocket translation endpoint for live landmark predictions.
- PyTorch inference through `HandFlowNet`.
- SQLAlchemy async sessions with PostgreSQL for saved sessions.
- Alembic migrations for reproducible database schema.
- Clerk-backed ownership checks for session access.
- Health checks, rate limiting, malformed request tests, and Docker
  deployment config.

## Recognition Modes

### Spelling Mode

Spelling Mode is the primary live path. The browser sends MediaPipe hand
landmarks, not raw video. The backend normalizes the 63-feature landmark
vector and predicts one fingerspelled letter at a time with PyTorch.

### Default Gesture Mode

Default Gesture Mode uses conservative landmark/rule logic for a small
set of whole-word gestures. It is separate from Spelling Mode so gesture
rules cannot override letter classification.

### DETR Enhanced Gesture Engine

The optional DETR Enhanced Gesture Engine detects whole-sign gestures
from camera frames. It is implemented but disabled by default because raw
frames have a different privacy profile and false positives can damage
trust.

DETR is exposed only if all gates pass:

- `ENABLE_DETR_GESTURE_ENGINE=true`
- `ENABLE_FRAME_INFERENCE=true`
- evaluated model bundle exists
- class-map sidecar exists
- evaluation report exists
- class is included in the evaluated allowlist
- user explicitly opts in through the frontend privacy notice

Current production DETR status: disabled. Proxy/synthetic negatives
validate the evaluation pipeline, but they are not real-world webcam
validation. Production enablement requires real negative data or a
credible external negative dataset. Safe exposed production DETR
gestures are currently none; `thank_you` is local/demo experimental only.

## AI Polish

The AI polish layer converts ASL-order fragments into concise English
while preserving meaning and avoiding invented details. Supported routes:

- server-side Groq default key
- user-provided Groq, Gemini, or Anthropic key
- local Ollama at `localhost:11434`, called from the user's browser

## Deployment

- Frontend: Vercel.
- Backend: Railway/Docker.
- Database: PostgreSQL, optional unless saved sessions are needed.
- Model artifacts: downloaded from persistent URLs at build/startup.
- CORS and WebSocket URLs are explicit deployment requirements.

## Scope Boundaries

HANDFLOW is not full ASL translation and is not a certified interpreter.
It is a real-time fingerspelling MVP with a small gesture vocabulary,
AI-assisted sentence reconstruction, and an evaluation-gated DETR
research subsystem.

