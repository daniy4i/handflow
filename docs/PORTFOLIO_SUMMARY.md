# HANDFLOW Portfolio Summary

HANDFLOW, also referred to as SIGNIFY in some project materials, is a
real-time ASL fingerspelling-to-text MVP. It is designed to demonstrate
how a noisy live ML signal can become a usable transcript through
stabilization, mode boundaries, user correction, and honest product UX.

The core live path uses MediaPipe Hands in the browser to extract hand
landmarks, sends those landmarks over FastAPI WebSockets, and classifies
fingerspelled letters with a PyTorch model. The frontend then builds
words and sentences from confirmed events rather than raw frame-level
predictions.

HANDFLOW is not full ASL translation, a certified interpreter, a medical
device, or an emergency communication tool. Its current product scope is
fingerspelling, a small conservative gesture vocabulary, and AI-assisted
sentence reconstruction.

## What It Shows

- Real-time browser hand tracking with MediaPipe landmarks.
- FastAPI WebSocket backend for low-latency recognition.
- PyTorch letter classifier for ASL fingerspelling.
- Explicit Spelling Mode and Gesture Mode so recognition paths do not
  override each other.
- Sentence builder with confirmed letters, words, gestures, undo,
  correction, quick phrases, and confidence-aware UX.
- AI polish that reconstructs ASL-order fragments such as
  `YESTERDAY I GO STORE BUY FOOD` into readable English.
- Privacy-first design: default live modes send landmarks, not raw video.
- Demo Mode for reliable portfolio walkthroughs, clearly labeled as
  simulated input.
- Deployment-ready full-stack setup with Vercel frontend, Railway/Docker
  backend, Postgres sessions, health checks, migrations, and tests.
- Evaluation-gated DETR Enhanced Gesture Engine implemented but disabled
  by default.

## DETR Status

The optional DETR Enhanced Gesture Engine is implemented as a research
subsystem for whole-sign frame detection. It is disabled by default and
requires explicit backend flags, an evaluated model bundle, an evaluation
report, a class allowlist, and frontend user consent before it can run.

The current DETR evaluation includes proxy/synthetic negative examples.
Those proxy negatives validate the evaluation pipeline, but they are not
real-world webcam validation. Production DETR remains blocked until real
negative data or a credible external negative dataset passes the
false-positive gates. Safe exposed production DETR gestures are currently
none; `thank_you` is only a local/demo experimental candidate.

## Portfolio Positioning

Position HANDFLOW as a full-stack applied ML product prototype:

- real-time ML inference
- multimodal frontend/backend coordination
- uncertainty-aware UX
- privacy-aware architecture
- provider-routed AI polish
- deployment and testing discipline
- honest scope control in an accessibility-adjacent domain

