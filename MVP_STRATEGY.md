# HANDFLOW — MVP Cut & Demo Strategy

Written from direct knowledge of the actual codebase, test results, and a
completed audit — not from the pitch deck. Where a claim below has a number
attached, that number came from a real run this session (`results.json`,
`AUDIT_REPORT.md`), not an estimate.

---

## 1. What we must build now

**Nothing new, mostly.** The core loop already works: webcam → MediaPipe
landmarks (browser-only) → WebSocket → HandFlowNet classifier → temporal
smoothing → word/sentence builder → AI polish. That loop is real, tested,
and the thing worth demoing. The work between now and a demo is *hardening
what exists*, not building new surface:

- **A demo-safe AI-polish fallback.** Right now, if every LLM provider
  fails (dead WiFi, rate limit, whatever), polish degrades to a tiny
  hardcoded dictionary of exact phrases (`local_asl_reconstruct` in
  `polish.py`) — anything outside that dictionary just gets
  title-cased and returned as-is. Fine as an emergency net for arbitrary
  input; not fine as the fallback for the *exact sentence you're about to
  demo on stage*. Before any live demo: pin the exact phrase(s) you'll
  sign, add them to that dictionary verbatim, and verify the "polished"
  output looks right with the network unplugged.
- **A real answer to the Docker/deployment blocker.** `backend/Dockerfile`
  hard-fails without `model/handflow_asl.pth`, which is gitignored, with no
  documented or automated way to produce it on a fresh clone or in CI.
  Today, a fresh Railway deploy would just fail. Pick one: fix it (Git LFS
  the checkpoint, ~5 min) or commit to demoing from a laptop you control
  with the backend running locally. Don't leave this undecided until the
  week of the demo.
- **A tighter gesture set for the demo script specifically.** Of the 7
  supported gestures, two share a single detector distinguished only by
  wrist height (`STOP` vs `HELLO` — same open-palm handshape,
  `detect_open_palm` in `gesture_rules.py`). That's a real, known ambiguity,
  not paranoia. For the demo, pick 3 unambiguous ones (I LOVE YOU, GOOD,
  OKAY all use distinct handshapes with no shared detector) and rehearse
  those specifically.

## 2. What we must delay

- **Chrome extension.** Built, type-checks, bundles — and has never once
  been opened in an actual browser against a real Google Meet call,
  because this was built in an environment with no way to do that. Delay
  it past any demo where something needs to *not fail live*.
- **Multi-provider AI selection UI.** Groq/Gemini/Anthropic/Ollama
  picker, user API key management — real engineering, zero demo value. An
  investor or interviewer does not care that there are four providers;
  showing one working polish transformation well beats showing a settings
  panel.
- **Session save/history.** Works now (the auth bug that made it a full
  IDOR is fixed), but it's a "did we build a real app" checkbox, not a
  "does the core idea work" proof point. Delay it out of the demo path
  entirely; keep it in the product for users who stick around.
- **Broader dataset/retraining work.** The 96.84% test accuracy is real
  and now leak-free (see §4), but it's one Kaggle dataset, static images,
  likely few signers. Genuinely improving real-world accuracy needs new
  data collection — that's real work, not a two-week fix, and not required
  to prove the concept works.
- **CI/CD, observability polish, the rest of `AUDIT_REPORT.md`'s Phase 2/3.**
  Needed before this is a real product. Not needed to prove the idea in a
  room.

## 3. What we should remove completely for MVP

- **The extension, from the narrative entirely.** Don't mention it exists.
  A half-working prototype someone might ask to see live is a liability,
  not a feature.
- **The `nothing`/no-hand class.** Already correctly dropped from the
  model (3 usable source images out of ~3,000 — MediaPipe correctly found
  no hand in the rest). Nothing to do here, just don't claim a "no hand
  detected" class exists as a trained capability — it's an upstream
  MediaPipe signal, not something HandFlowNet does.
- **Provider-count and architecture-diagram bragging in the pitch itself.**
  Save it for a technical deep-dive if asked. The demo should be about the
  translation working, not the stack.
- **Free-form live signing by someone who doesn't know ASL.** If a judge
  or investor wants to "try it themselves," free-form fingerspelling by a
  non-signer, un-rehearsed, in front of an audience, is the single
  riskiest thing you could put in a demo. Redirect: "let me show you" +
  rehearsed script, offer a hands-on try *after* the formal demo, off
  stage, low stakes.

## 4. What claims we should avoid making

- **"Full ASL translation."** Explicitly ruled out by this project's own
  non-negotiables, and correctly not claimed anywhere in the current UI
  copy (checked `HowItWorksModal.tsx` directly). Keep it that way — the
  honest claim is fingerspelling + a curated gesture set + AI-assisted
  cleanup.
- **A bare accuracy percentage with no context.** 96.84% test accuracy is
  real, reproducible (`evaluate.py` independently confirms it), and — as of
  this session — no longer inflated by a train/test leakage bug the
  previous pipeline had. But it's measured on one Kaggle dataset of static
  images, not validated against diverse live signers or webcam conditions.
  If you say the number, say the caveat in the same breath. If a technical
  interviewer asks "what dataset, how was it split, is there leakage" —
  the honest answer now is: `grassknoted/asl-alphabet`, grouped stratified
  split so mirror-augmented pairs never cross train/test, previously had a
  leakage bug that's fixed. That's a genuinely good answer *if you have
  it ready*. Don't get caught not knowing your own number's provenance.
- **"Production-ready" / "enterprise-ready."** Not true. Docker build has
  a known blocker, there's no CI, the model is single-dataset. Say
  "working prototype with a real ML pipeline" instead — it's true and it's
  still impressive.
- **Implying Gesture Mode is machine-learned.** It's a hand-written
  geometric heuristic on MediaPipe landmarks (documented as such in
  `gesture_rules.py`'s own module docstring), not a trained classifier.
  This is fine to say — "a fast rule-based layer for a curated set of
  common signs, separate from the trained fingerspelling model" is an
  honest and reasonable design decision to defend if asked. Don't let
  anyone walk away thinking it's ML when it isn't.
- **Sub-50ms as an end-to-end latency claim.** The *model forward pass* is
  genuinely tiny (4-layer MLP, ~53K params) and sub-50ms is highly
  plausible for that specific step — but it was never benchmarked and
  logged in this codebase, and it is absolutely not the same number as
  "time from handshape to on-screen letter," which is dominated by the
  ~480ms hold-to-confirm window (by design — that's the temporal smoothing
  requirement, not a bug). If asked about latency, talk about *inference*
  latency (plausible, small model) separately from *confirmation* latency
  (deliberately ~0.5s, for stability) — conflating them is where this
  claim gets you in trouble.

## 5. What demo flow will look strongest

Fingerspelling is slow by design (~0.5s hold per letter) — a 5-letter word
takes ~3+ seconds of a presenter standing still with their hand up. That's
fine for one word, tedious for a full sentence. Lead with the fast part,
use fingerspelling to establish credibility, close with the "aha":

1. **10-second framing.** "HANDFLOW reads ASL fingerspelling and common
   signs from your webcam, live, and turns them into English — the video
   never leaves your browser, only hand coordinates do." (This sentence is
   both true and your strongest differentiator — say it early.)
2. **Spelling Mode, one short rehearsed word.** Sign something specific and
   short (a name, "HELLO") — establishes "yes, this is really reading my
   hand in real time," without dragging.
3. **Switch to Gesture Mode, 2-3 rehearsed signs (I LOVE YOU, GOOD, OKAY).**
   This is your fastest, most visually satisfying moment — one motion,
   instant word, no letter-by-letter wait. Lean on this for the "wow."
4. **AI Polish, the actual centerpiece.** Show the raw ASL-order gloss
   sitting next to the polished English sentence. This is the moment that
   needs zero ASL knowledge to land — "YESTERDAY I GO STORE BUY FOOD" →
   "Yesterday I went to the store to buy food" sells itself.
5. **Close on the architecture claim, one sentence.** Privacy-by-design
   (video local-only) is a real technical decision, not a marketing line —
   say it as one, and let it double as your answer to the inevitable
   "how do you handle privacy" question.

## 6. Technical risks that could ruin the demo

Ranked by how likely they are to actually bite:

1. **Venue WiFi kills the AI Polish network call.** Conference/investor
   WiFi is unreliable almost by tradition. Mitigate: rehearsed phrases in
   the local fallback dictionary (§1), or run Ollama locally on the demo
   machine so polish never leaves the laptop.
2. **Bad lighting degrades hand tracking.** The model was trained on
   controlled Kaggle photos; stage/conference lighting is often worse and
   more variable than that. Mitigate: test the actual venue lighting
   beforehand if at all possible; bring a small clip-on light as backup.
3. **Fingerspelling feels slow on stage if the script isn't tight.**
   Mitigate: short, rehearsed words only in the live segment (§5).
4. **STOP/HELLO gesture ambiguity misfires.** Same detector, disambiguated
   only by hand height. Mitigate: don't demo those two; use I LOVE
   YOU/GOOD/OKAY instead (§1, §3).
5. **Camera permission / browser state on unfamiliar hardware.**
   Mitigate: use a machine and browser profile that's already
   authorized, tested that morning.
6. **WebSocket disconnect mid-demo.** Reconnect logic and a visible
   "reconnecting" banner both exist and were verified this session — this
   is the one risk that's already reasonably well mitigated in the code.
   Still worth testing on the actual demo network once beforehand.
7. **Someone asks to try it themselves, live, unrehearsed.** Not a code
   risk — a narrative risk. Have an answer ready that redirects
   gracefully (§3).

Explicitly *not* a demo risk: the training-run instability observed this
session (validation loss diverged after epoch 7 during the retrain).
Early stopping only saves a checkpoint when validation loss improves, so
the shipped model is from the healthy epoch 6, untouched by the later
divergence. It's worth knowing about before the next retrain, not before
this demo.

## 7. Fallback / demo-safe mode

Build this as an actual, literal mode — not a mental checklist:

- **Local-only AI polish for the demo build.** Point the polish call at
  Ollama running on the demo machine (or the expanded local fallback
  dictionary from §1) so the single most likely live-network failure
  can't happen. Verify by disabling WiFi entirely and running the full
  script once.
- **Pre-authorized camera + a tested machine/browser/lighting
  combination.** Not "whatever's available on site."
  Same laptop, same browser profile, tested that day.
- **A pinned script: exact words to fingerspell, exact gestures, exact
  final sentence.** Rehearsed enough times that it's boring to you — that's
  the point.
- **A recorded backup run.** Not to fake anything live — as the thing you
  play if hardware genuinely fails and the choice is "dead air" vs. "here's
  a recording of it working." Say so if you use it.
- **Backend running locally, not on a fresh cloud deploy.** Given the
  known Docker/model-artifact blocker (§1), a from-scratch Railway deploy
  the morning of a demo is a real risk that has an easy fix: don't do
  that. Run it on the laptop.

## 8. Two-week execution plan

Goal: the demo is bulletproof. Nothing else matters this window.

**Days 1-3**
- Decide and execute: fix the Docker/model-artifact blocker (Git LFS,
  ~5 min of actual work) or formally commit to a local-only demo. Don't
  leave this open.
- Expand `local_asl_reconstruct`'s fallback dictionary with the exact
  demo script's phrases; verify polish works correctly with WiFi off.
- Pick and lock the 3 demo gestures (I LOVE YOU, GOOD, OKAY); confirm
  they don't misfire against each other or against STOP/HELLO in casual
  testing.

**Days 4-7**
- Real human testing of Spelling + Gesture Mode under non-Kaggle
  conditions: your actual webcam, your actual lighting, multiple times.
  This is the single highest-value thing you can do this week — the model
  has never been validated outside a held-out slice of its own training
  distribution.
- Write and lock the exact demo script (words, gestures, final sentence).
- Build the literal demo-safe mode: Ollama or dictionary-only polish, no
  external calls in the critical path.

**Days 8-11**
- Full run-throughs, ideally on the actual demo hardware and, if
  possible, the actual venue.
- Fix whatever breaks. It will not be nothing.
- Record the backup video.

**Days 12-14**
- Final rehearsals. Test with WiFi off. Test with a cold machine (fresh
  boot, camera permission from scratch, timed).
- Freeze the build. No changes in the last 48 hours except critical bug
  fixes discovered in rehearsal.

## 9. Four-week execution plan

Weeks 1-2: identical to the two-week plan above — the demo has to be solid
regardless of how much runway exists after it.

**Week 3**
- If real-world testing (week 1) surfaced consistent failure modes beyond
  R/U and the known gesture ambiguity, address the highest-impact one —
  but resist the urge to retrain broadly in a week; that's a research
  project, not a sprint task.
- Stand up a minimal CI workflow (backend pytest, frontend
  tsc/lint/vitest/build) so nothing regresses silently between now and
  the event — this is cheap and has already prevented real bugs this
  session.
- Solve the deployment story properly: working Railway + Vercel deploy as
  a *backup/proof-of-concept* path, not the primary demo path. Prove the
  product can run in the cloud without betting the live demo on it.

**Week 4**
- UI polish pass, but scoped strictly to what's visible in the demo flow
  — don't let this expand into "make the whole app pretty."
  the confidence/quality-estimate UI, and the temporal smoothing) are
  consistent and don't overclaim anything flagged in §4.
- Final rehearsals on demo hardware, stress-test with WiFi off and a cold
  machine, backup video ready and current.
- If there's slack time left: this is where you'd start the *next* phase
  (broader dataset collection, the extension's real-browser testing) —
  explicitly not part of proving the demo, explicitly the start of the
  next milestone.

## 10. Final investor/interviewer demo script

*(~3-4 minutes, spoken parts in plain text, actions in brackets)*

> "I'm going to show you HANDFLOW — it reads American Sign Language from a
> webcam and turns it into text, live, in the browser.
>
> One thing up front, because it matters: the video never leaves your
> browser. [gesture at screen] Everything you're about to see runs the
> hand-tracking model locally — only the coordinates of your hand joints,
> not video, ever get sent anywhere. That's a deliberate privacy decision,
> not an accident.
>
> [Open Spelling Mode] This is fingerspelling mode — it reads individual
> letters. [Sign a short, rehearsed word, e.g. your name] You can see it
> building the word letter by letter as I hold each shape.
>
> [Switch to Gesture Mode] This is gesture mode — a faster path for common
> whole signs. [Sign I LOVE YOU] One motion, instant word. [Sign GOOD]
> [Sign OKAY] These aren't spelled out — they're recognized as complete
> signs.
>
> [Point to the sentence being built, or load a pre-built example] Now
> here's the part I actually want you to pay attention to. What I just
> signed is grammatically raw — that's genuinely how ASL is structured,
> topic-first, no articles, no 'to be' verbs. Watch what happens when I
> hit polish. [Click Polish] That's an AI cleanup step that understands
> ASL grammar specifically — not a generic grammar checker — and turns
> that into a real English sentence.
>
> [Pause here — let it land]
>
> To be direct about where this is and isn't: this handles fingerspelling
> and a curated set of common signs plus AI-assisted cleanup — it does not
> claim to translate full ASL, and we're not pretending otherwise. What it
> does do, it does live, it does with the video staying on your device,
> and the letter classifier underneath is at 96.8% accuracy on held-out
> test data with a properly leak-free evaluation split — which, if you've
> looked at ML demos before, you know is a claim worth being precise
> about, so ask me how that split works if you want the real answer.
>
> Happy to take it further — questions, or you're welcome to try it
> yourself in a minute."

Notes on delivery:
- The "to be direct about where this is and isn't" beat is doing real
  work — saying your own limitations before someone else finds them is a
  credibility move, not a weakness, especially with a technical audience.
- "Ask me how that split works if you want the real answer" is a genuine
  invitation, not a rhetorical flourish — you now actually have that
  answer (§4). Use it if asked.
- Do not ad-lib the fingerspelled word or the gestures. Everything in
  brackets is pre-decided and rehearsed, per §7.
