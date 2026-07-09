# LinkedIn Post Draft

I built HANDFLOW, a real-time ASL fingerspelling-to-text prototype.

The interesting part was not just training a classifier. It was turning
noisy real-time predictions into a product experience a user can
understand, correct, and trust.

What is inside:

- MediaPipe Hands extracts landmarks in the browser
- FastAPI + WebSockets stream recognition requests
- PyTorch classifies fingerspelled letters from hand landmarks
- Stabilizers confirm letters and gestures only after a steady hold
- A sentence builder handles undo, corrections, quick phrases, and
  transcript construction
- AI polish reconstructs ASL-order text into natural English using Groq,
  Gemini, Anthropic, or local Ollama
- Demo Mode is clearly labeled simulated input, so the product can be
  shown reliably without pretending the model is perfect
- The backend is deployment-ready with Docker, Railway config,
  PostgreSQL sessions, health checks, migrations, and tests

I was careful not to claim full ASL translation. HANDFLOW focuses on
fingerspelling, a small conservative gesture set, and ASL-aware sentence
reconstruction. It is not a certified interpreter.

I also implemented an optional DETR Enhanced Gesture Engine for whole
signs, but it stays disabled and evaluation-gated. A proxy/synthetic
negative dataset validates the evaluation pipeline, but it does not prove
real-world false-positive safety. Production DETR remains blocked until
real webcam negatives or a credible external negative dataset passes.

The bigger lesson: applied AI is not just model accuracy. It is
confidence, correction paths, privacy, failure states, deployment, tests,
and honest UX.

Stack: Next.js, TypeScript, MediaPipe, FastAPI, WebSockets, PyTorch,
PostgreSQL, Clerk, Docker, Railway, Vercel.

