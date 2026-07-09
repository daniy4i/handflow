# HANDFLOW Demo Script

Use this path for portfolio reviews, interviews, and recorded demos. The
goal is to show the product clearly without overstating recognition
quality.

## Setup

- Frontend: `http://localhost:3000`
- Demo page: `http://localhost:3000/demo`
- Backend health: `http://localhost:8000/health`

Before starting, frame the project accurately:

> HANDFLOW is a real-time ASL fingerspelling-to-text MVP. It is not full
> ASL translation and it is not a certified interpreter. The demo shows
> the product pipeline, privacy decisions, and how uncertain recognition
> becomes editable text.

## Recommended Flow

1. Open the landing page.
2. Explain the scope: fingerspelling, a small reliable gesture set, and
   AI-assisted sentence reconstruction.
3. Open `/demo` or `/translate`.
4. Switch to **Demo Mode**.
5. Select `YESTERDAY I GO STORE BUY FOOD`.
6. Play the phrase.
7. Point out that Demo Mode is simulated input, but it uses the same word
   and sentence-building logic as Live Mode.
8. Run AI polish.
9. Show the before/after:
   - Raw ASL-order text: `YESTERDAY I GO STORE BUY FOOD`
   - Polished English: a concise natural-language reconstruction.
10. Switch back to **Live Mode**.
11. Show **Spelling Mode** with webcam landmarks and landmark-only
    recognition.
12. Mention the live architecture: MediaPipe extracts landmarks in the
    browser, FastAPI WebSockets carry recognition requests, and a PyTorch
    classifier predicts fingerspelled letters.
13. Switch to default **Gesture Mode** and explain that it uses
    conservative landmark/rule logic for a small gesture set.
14. Explain the DETR Enhanced Gesture Engine:
    - implemented
    - disabled by default
    - evaluation-gated
    - not production-ready
    - proxy negatives validate the pipeline only
    - real webcam negatives or credible external negatives are required
      before production enablement

## Talk Track

The most important product decision is that HANDFLOW does not write raw
model predictions directly into the transcript. It confirms letters and
gestures through stabilization, hold timing, confidence thresholds,
cooldowns, undo, and mode boundaries. The sentence builder receives
confirmed events, not every frame-level guess.

The privacy story is also part of the architecture. Spelling Mode and
default Gesture Mode send numeric MediaPipe landmarks, not raw video.
Optional DETR frame inference has a different privacy profile, so it is
separate, opt-in, and disabled until evaluation passes.

## Things Not To Claim

- Do not claim full ASL translation.
- Do not claim certified interpreter behavior.
- Do not claim medical, emergency, or accessibility compliance.
- Do not claim DETR is production-ready.
- Do not imply Nick Renotte or SignDETR endorses HANDFLOW/SIGNIFY.
