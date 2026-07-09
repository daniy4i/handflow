# HANDFLOW — Technical Architecture Audit

Auditor stance: this is a pre-launch review. Nothing below is softened. Severity
is judged against "would I let this touch real users' data / real money."

**Update (post-audit):** the session IDOR (§8.1, blocker) has been fixed and
is covered by 15 new tests, and the `landmarks.csv` gitignore gap (§9.3,
high) has been fixed. See the "FIXED" notes inline at §4 items 1/2, §8.1,
and §9.3. §9.1 (the Docker build's model-artifact dependency, blocker) is
still open. Everything else in this report reflects repo state as of the
original audit and has not been re-verified since.

Severity rubric used throughout:
- **blocker** — exploitable security hole, or breaks core functionality, or blocks a
  reproducible build/deploy.
- **high** — real bug, real methodology flaw, or a missing feature the PRD promised.
- **medium** — should fix before wider use; not actively dangerous today at low traffic.
- **low** — cleanup, dead code, nice-to-have.

---

## 1. Current architecture summary

Three surfaces, one backend:

- **`frontend/`** — Next.js 14 App Router, TypeScript, Tailwind, Clerk auth (optional —
  falls back to no-auth if `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY` is unset). MediaPipe
  Hands runs in-browser; only landmarks go over the wire. Core translate UI is a
  single ~1150-line component (`TranslateExperience.tsx`) composed with ~15 smaller
  components. State machines for letter/gesture temporal smoothing and word/sentence
  building are pure, unit-tested TS modules in `src/lib/`.
- **`backend/`** — FastAPI + Uvicorn. One WebSocket endpoint (`/ws/translate`) does
  real-time inference: a small PyTorch MLP (`HandFlowNet`) for fingerspelling, a
  hand-written geometric-heuristic classifier (`GestureRules`, explicitly *not*
  ML-trained, honestly labeled as a stub) for 7 whole-word gestures. Six REST routers
  layer on top: polish (4 LLM providers), autocomplete/autocorrect, sentence
  suggest/complete/translate, saved-session CRUD, quick phrases, health. PostgreSQL
  via SQLAlchemy async ORM, no migration tool.
- **`extension/`** — a separate MV3 Chrome extension package (Google Meet only),
  built this session. Duplicates the frontend's stabilizer/sentence-builder logic as
  hand-copied files because it can't share a build pipeline with `frontend/`. Not
  yet tested in a real browser.

Data flow for the core loop: browser webcam → MediaPipe Hands (browser) → landmarks
JSON → WebSocket → `HandFlowPredictor.predict()` → prediction JSON → browser-side
temporal smoothing (`LetterStabilizer`/`GestureStabilizer`) → sentence builder →
optional REST call to an LLM provider for "polish."

No CI/CD exists. No `.github/` directory. Three independent test suites (backend
pytest, frontend vitest, extension tsc) exist and pass individually but nothing runs
them automatically on push/PR.

---

## 2. What is already implemented

Genuinely working, not just scaffolded:

- Local-only webcam + landmark-only transmission (frontend `HandTracker.tsx`,
  extension `handsTracker.ts`) — architecturally correct, verified by reading.
- Real-time WebSocket inference contract, mode-locked per connection
  (`spelling`/`gesture`), verified separate by backend test
  (`backend/tests/test_predictor.py`).
- Frame-rate-independent temporal smoothing for both letters and gestures
  (`LetterStabilizer`, `GestureStabilizer`), each with hold duration + cooldown,
  unit-tested (11 tests total between them).
- Source-agnostic word/sentence state machine (`sentenceBuilder.ts` reducer),
  15 unit tests, correctly keeps gesture-word insertion decoupled from
  letter-by-letter spelling.
- Undo (letter-or-word), clear word, clear sentence, manual add-word, auto-commit
  timeout — all implemented and tested.
- AI polish against 4 providers (Groq default, user Groq/Gemini/Anthropic keys,
  local Ollama called directly from the browser, never proxied). Consistent
  fallback-to-local-heuristic behavior across all 4 as of this session's work.
  14 backend tests cover routing/fallback.
- A real (if primitive) fingerspelling classifier: 4-layer MLP, 29 classes,
  trained on a real (if flawed — see §7) dataset, with a saved checkpoint,
  scaler, and label encoder.
- Chrome extension prototype: draggable/resizable panel, Start/Stop, mode toggle,
  copy/undo/clear, private-mode blur, all wired to the same backend contract.
  Never run in an actual browser — see §9.

---

## 3. What is missing from the PRD

Treating the explicit non-negotiable requirements stated for this project as the
PRD (no separate PRD document exists in the repo — see §9 for why that itself is a
problem):

| PRD requirement | Status |
|---|---|
| 1. Webcam video stays local | **Met.** Verified — video never leaves the browser in either frontend or extension. |
| 2. Only landmarks sent to backend | **Met.** |
| 3. Backend inference <50ms | **Unverified.** `inference_ms` is measured and returned per-frame but never logged, aggregated, or benchmarked anywhere in the repo. The architecture (tiny MLP) makes it plausible, but "plausible" isn't "verified." No load test exists. |
| 4. UI smooth at 24-30fps | **Unverified, and actively undermined.** Three `console.log` calls fire on every single frame message (see §5). No FPS regression test exists. |
| 5. Spelling/Gesture Mode separate | **Met and tested.** |
| 6. Must not claim full ASL translation | **Mostly met**, one imprecise claim (see §5, HowItWorksModal). |
| 7. Temporal smoothing | **Met and tested.** |
| 8. Undo/clear/add word/polish/save-if-authenticated | **Undo/clear/add-word/polish: met. "Save session if authenticated": broken.** "Authenticated" is not actually verified anywhere server-side — see §8, this is the single most serious finding in this audit. |

Additional things a reasonable PRD for a product at this stage would include but
that don't exist anywhere in this repo:
- No rate limiting / abuse protection on any endpoint, despite four of them calling
  paid third-party APIs with the project's own default credentials.
- No observability: no structured logging, no error tracking (Sentry or similar),
  no metrics export. `print()` and `console.log` are the entire logging strategy.
- No CI/CD.
- No documented path from fresh clone to a trained model (the Dockerfile assumes
  `model/handflow_asl.pth` already exists and is gitignored — see §9).
- No accuracy/latency numbers persisted anywhere in the repo (no `results.json`,
  no benchmark report) despite the UI making specific numeric claims to users.

---

## 4. What is broken or risky (index)

This is the short list of everything that should stop a launch. Full detail with
file/line/why/fix is in §5-9; this is just the triage view.

| # | Issue | Severity | Section |
|---|---|---|---|
| 1 | Full IDOR on saved sessions — read/write/delete any user's data with a guessed/observed ID, zero auth check | **blocker — FIXED** | §8 |
| 2 | No authentication anywhere in the backend — "save session if authenticated" (PRD #8) is not actually enforced | **blocker — FIXED** (for the sessions endpoints; other endpoints are unauthenticated by design, see §8.2) | §8 |
| 3 | Docker build requires a gitignored model file with no documented way to produce it in a fresh clone/CI | **blocker — still open** | §9 |
| 4 | No rate limiting on 3 routers that call paid LLM APIs with the project's shared default key | **high** | §6, §8 |
| 5 | No CI/CD — three test suites exist and are never run automatically | **high** | §9 |
| 6 | No error boundary anywhere in the frontend — any uncaught exception white-screens the entire app | **high** | §5 |
| 7 | `nothing` class in the fingerspelling model has 4 usable training rows (out of 3,000 source images) and is structurally excluded from val/test | **high** | §7 |
| 8 | Train/test split has data leakage via unhandled flip-augmentation pairs | **high** | §7 |
| 9 | `next.config.js` and `next.config.mjs` both exist; Next.js loads one and silently drops `reactStrictMode: true` | **high** | §5 |
| 10 | No database migration tool — schema changes will not apply to a deployed DB | **high** | §6 |
| 11 | DB connectivity failures at startup are silently swallowed; app serves traffic anyway and then 500s on first DB-touching request | **high** | §6 |
| 12 | Kaggle dataset download requires undocumented personal API credentials with zero mention in README/requirements.txt | **high** | §7 |

---

## 5. Frontend issues

### 5.1 No error boundary anywhere — blocker-adjacent, rated high
- **Files:** entire `frontend/src/app/` tree (no `error.tsx`, no `global-error.tsx`),
  `frontend/src/components/QuickPhrases.tsx:48`.
- **Why it matters:** confirmed via full-tree search — zero error boundaries exist.
  `QuickPhrases.tsx`'s `saveRecentPhrases` writes to `localStorage` with no
  try/catch; in Safari private browsing (which throws on `localStorage.setItem`)
  or a full storage quota, clicking a quick phrase throws inside a click handler
  and white-screens the entire app with no recovery path. This is not hypothetical
  — it's a specific, reachable crash with no safety net anywhere above it.
- **Fix:** add `app/error.tsx` and `app/global-error.tsx` at minimum. Wrap the
  `localStorage` write in try/catch. Audit for other unguarded browser-storage
  calls (there's a pattern of direct `localStorage` access without guards across
  the app — `useWordBuilder.ts` speed-mode toggle does the same thing).
- **Severity: high.**

### 5.2 `next.config.js` / `next.config.mjs` both exist
- **Files:** `frontend/next.config.js` (sets `reactStrictMode: true`),
  `frontend/next.config.mjs` (empty `{}`).
- **Why it matters:** Next.js loads exactly one config file, not both. The presence
  of a deliberately-configured `.js` file alongside an empty `.mjs` stub strongly
  suggests `reactStrictMode` is being silently dropped. Strict Mode is what catches
  double-invocation bugs, unsafe effects, etc. in dev — losing it silently means a
  whole class of bugs stops surfacing during development.
- **Fix:** delete one. Keep `next.config.mjs` (ESM is the modern default) and move
  `reactStrictMode: true` into it, or delete `.mjs` and keep `.js`. Verify with
  `next info` or a build log which one Next.js actually reports loading.
- **Severity: high.**

### 5.3 Hot-path `console.log` — 3 confirmed locations, fire 24-30x/second
- **Files:** `frontend/src/hooks/useHandFlowWebSocket.ts:125`,
  `frontend/src/hooks/useWordBuilder.ts:361`, `frontend/src/hooks/useWordBuilder.ts:457`.
- **Why it matters:** every single WebSocket prediction message and every processed
  frame triggers a `console.log` with object literal construction. At 24-30fps for
  the lifetime of a session, this is real main-thread work (console I/O is
  synchronous) and directly works against PRD requirement 4 ("UI should feel smooth
  at 24-30 FPS"). It also spams DevTools into unusability for anyone actually
  debugging.
- **Fix:** strip these or gate behind a `DEBUG` flag read once at module load
  (`const DEBUG = process.env.NODE_ENV !== "production"`), not a runtime check
  inside the hot loop.
- **Severity: medium** (not blocker — it's not literally broken, but it directly
  contradicts a stated non-negotiable requirement and has an easy fix).

### 5.4 `AuthenticatedTranslatePage.tsx` / `HistoryDrawer.tsx` — auth theater
- **Files:** `frontend/src/components/AuthenticatedTranslatePage.tsx:7-19`,
  `frontend/src/components/HistoryDrawer.tsx:44-65, 67-86`.
- **Why it matters:** `AuthenticatedTranslatePage` passes `user?.id` (a raw Clerk
  client-side string, no token) to `HistoryDrawer`, which sends it as a plain URL
  path segment (`GET /api/sessions/{userId}`) with **no `Authorization` header, no
  Clerk session JWT, nothing**. The backend (see §8) does not verify this string
  against anything. This is the frontend half of a full IDOR — see §8 for the
  complete picture, this entry exists to record that the frontend actively
  participates in the broken pattern rather than mitigating it.
- **Fix:** call Clerk's `getToken()` and send it as a Bearer token; verify it
  server-side (see §8 fix). Do not treat `user.id` as sufficient identity for any
  request.
- **Severity: blocker** (counted once, in §8, to avoid double-counting — flagged
  here for completeness since it's a real frontend code smell independent of the
  backend fix).

### 5.5 `DictionaryPanel.tsx` search race condition
- **Files:** `frontend/src/components/DictionaryPanel.tsx:60-84`.
- **Why it matters:** the search function has no `AbortController`. Typing quickly
  can let a slow, stale request resolve after a newer one, overwriting fresh
  results with old ones. The adjacent `browse` effect in the same file correctly
  uses `AbortController` — this is an inconsistency, not a missing pattern.
- **Fix:** apply the same `AbortController` pattern used in the browse effect.
- **Severity: medium.**

### 5.6 `ASLReference.tsx` N+1 fetch pattern
- **Files:** `frontend/src/components/ASLReference.tsx:236-268`.
- **Why it matters:** opening the drawer fires one `browse` call, then up to 50
  individual `lookup` fetches via `Promise.all`. That's 51 HTTP round-trips to open
  a reference panel. Fine at current traffic, will not scale, and is needless
  backend load for a static-ish reference dataset.
- **Fix:** add a batch endpoint (`GET /api/dictionary/browse?include_details=true`)
  or just return full entries from the browse call in the first place.
- **Severity: medium.**

### 5.7 `MetricsPanel.tsx` re-renders every frame regardless of visibility
- **Files:** `frontend/src/components/MetricsPanel.tsx:55-89`.
- **Why it matters:** it's always mounted inside `TranslateExperience`, receives
  frame-cadence props (`inferenceMs` etc.), is not wrapped in `React.memo`, and runs
  a `setInterval` tick every second even while its own drawer is closed and
  invisible. Contributes unnecessary render churn during exactly the workload
  (live inference) where frame budget matters most.
- **Fix:** wrap in `React.memo`; gate the `setInterval` on the drawer's open state.
- **Severity: medium.**

### 5.8 `HowItWorksModal.tsx` — one imprecise claim, one to verify
- **Files:** `frontend/src/components/HowItWorksModal.tsx:17, 29`.
- **Why it matters:** "trained on 87,000 ASL images" (line 17) is numerically
  accurate for the *raw source dataset* (29 classes × 3,000 images = 87,000,
  confirmed by counting files on disk) — this claim is fine, don't touch it. But it
  implies 87,000 clean training examples, which is misleading given §7's findings:
  MediaPipe landmark extraction failed on the vast majority of the `nothing`
  class (4 of 3,000 usable), and the actual trained dataset is 126,004 rows
  (raw images plus flip-augmentation), not 87,000. Separately, line 29's claim that
  Gemini and Anthropic are available providers should be spot-checked against
  `AISettings.tsx`/`useAIPolish.ts` — I confirmed those *are* wired up correctly
  (both were built and tested this session), so this specific claim is currently
  true, but it's the kind of copy that goes stale silently if a provider is ever
  removed without updating this file.
- **Fix:** low priority. If touched, reword line 17 to something defensible either
  way, e.g. "trained on landmarks extracted from ~87,000 labeled hand images."
- **Severity: low.**

### 5.9 Hardcoded `http://localhost:8000` fallback scattered across ~5 files
- **Files:** `frontend/src/components/HistoryDrawer.tsx:25`,
  `frontend/src/components/DictionaryPanel.tsx:6`,
  `frontend/src/components/QuickPhrases.tsx:6`, plus others already known
  (`TranslateExperience.tsx`, `useWordBuilder.ts`, `useAIPolish.ts`).
- **Why it matters:** each file independently does
  `process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000"`. If the env var is
  missing in a production build, every one of these silently and independently
  falls back to localhost, failing in a way that's hard to diagnose (every feature
  breaks slightly differently depending which fallback fired first) instead of
  failing loudly at startup.
- **Fix:** centralize into one `src/lib/config.ts` export, and consider throwing/
  warning loudly in production builds if the env var is absent rather than
  silently defaulting.
- **Severity: medium.**

### 5.10 Dead code
- **Files:** `frontend/src/components/GestureIcons.tsx:69-78` (`ASLAIcon`, never
  imported anywhere).
- **Fix:** delete it, or wire it in if it was meant to be used.
- **Severity: low.**

### 5.11 No component/integration test coverage
- **Files:** entire `frontend/src/components/` tree, `TranslateExperience.tsx`.
- **Why it matters:** all existing frontend tests are pure-module unit tests
  (`src/lib/*.test.ts`). Zero tests exercise the actual React components, the
  hook-to-UI wiring, or user flows. A regression in `TranslateExperience.tsx`
  (1150+ lines, the app's core surface) would not be caught by any automated test.
- **Fix:** add `@testing-library/react` + `jsdom` to devDependencies (currently
  absent — confirmed), write at least smoke tests for the translate flow.
- **Severity: medium.**

---

## 6. Backend issues

### 6.1 No authentication layer anywhere — see full writeup in §8.1
Cross-referenced here because it's as much a backend architecture gap as a
security bug: there is no `Depends()`-based auth dependency defined anywhere in
`backend/`, confirmed by grep across the whole routers/ tree.

### 6.2 No rate limiting on any endpoint, several call paid third-party APIs
- **Files:** `backend/routers/polish.py` (all 4 provider endpoints),
  `backend/routers/autocomplete.py:337-377, 416-455`,
  `backend/routers/sentence_ai.py:176-300` (all 3 endpoints).
- **Why it matters:** `sentence_ai.py`'s three endpoints have *no caching at all*
  (unlike `autocomplete.py`, which at least has an in-memory cache) and call the
  paid Groq API on every single request. Combined with zero rate limiting and zero
  authentication, anyone who finds the backend URL can run up the project's Groq
  bill arbitrarily. This is the most concrete, quantifiable financial risk in the
  whole repo.
- **Fix:** add `slowapi` or equivalent per-IP rate limiting at minimum before any
  public deployment. Add request-size caps. Consider requiring auth for the
  "own-key" provider paths at least (they're less risky since the user's own key
  is charged, but still worth throttling to prevent hot-looping bugs from burning
  a user's own quota).
- **Severity: high.**

### 6.3 Unbounded in-memory caches
- **Files:** `backend/routers/autocomplete.py:20-21`
  (`_autocomplete_cache`, `_autocorrect_cache`).
- **Why it matters:** plain dicts with no LRU/TTL/max-size, keyed by exact input
  text. Under sustained varied traffic this grows forever — a slow memory leak that
  will eventually OOM a long-running process. Contrast with
  `_load_vocabulary_words` in the same area of the codebase, which correctly uses
  `@lru_cache(maxsize=1)`.
- **Fix:** switch to `functools.lru_cache` with a bounded size, or a proper TTL
  cache (`cachetools`).
- **Severity: medium.**

### 6.4 No database migration tool
- **Files:** `backend/database.py:26-28` (`init_db` uses
  `Base.metadata.create_all`), confirmed no `alembic` anywhere in the actual
  project source (only unrelated vendored references inside `venv/`).
- **Why it matters:** `create_all` only creates tables that don't exist yet — it
  never alters existing tables. The first time `TranslationSession`'s schema needs
  to change (a new column, a new index) after this has been deployed with real
  data in it, there is no tooling to apply that change. The schema will silently
  drift from the model definition in `models/session.py` with no error and no
  warning.
- **Fix:** introduce Alembic now, before there's production data to migrate around.
  This gets exponentially more painful the longer it's deferred.
- **Severity: high.**

### 6.5 Startup DB failures are silently swallowed
- **Files:** `backend/main.py:32-35`
  (`except Exception as exc: print(f"Database initialization skipped: {exc}")`).
- **Why it matters:** if the database is unreachable or misconfigured at startup,
  the app starts anyway and accepts traffic. The *first* real user to hit any
  session-related endpoint gets an unhandled exception / 500, rather than the
  deploy failing fast with a clear "DB unreachable" error at the point it actually
  happened. This turns a config problem into a confusing runtime bug reported by
  users.
- **Fix:** fail startup loudly if `DATABASE_URL` is set but unreachable; only
  tolerate a missing DB if session-saving is explicitly configured as optional
  (e.g., a `SESSIONS_ENABLED` flag), and if so, disable the session routes
  entirely rather than leaving them mounted and broken.
- **Severity: high.**

### 6.6 `TranslationSession.user_id` has no referential integrity
- **Files:** `backend/models/session.py:22`.
- **Why it matters:** there is no `users` table anywhere in this schema.
  `user_id` is a free-floating, unvalidated string column. Combined with §8.1,
  this means the database itself has no concept of "a valid user" — any string
  is accepted as an owner. Even after fixing the auth bug, the schema doesn't
  enforce that saved sessions belong to real, known identities.
- **Fix:** either maintain a minimal `users` table synced from Clerk (webhook or
  lazy-create on first authenticated request) with a real foreign key, or at
  minimum validate `user_id` format server-side against Clerk's expected ID shape.
- **Severity: high** (compounds §8.1; not independently exploitable but a real
  data-integrity gap once auth is fixed).

### 6.7 Dead/stub router files
- **Files:** `backend/routers/health.py` (3 lines, zero endpoints — the real
  `/health` route lives directly on `app` in `main.py`),
  `backend/routers/translate.py` (3 lines, zero endpoints — the real translation
  logic is the `/ws/translate` WebSocket in `main.py`, not this router),
  `backend/routers/ollama_proxy.py` (docstring-only, no code at all, not imported
  anywhere).
- **Why it matters:** all three are misleading — a reader would reasonably expect
  `translate.py` to contain translation endpoints and `health.py` to contain the
  health check. They're both `include_router`'d in `main.py` for zero actual
  effect. `ollama_proxy.py` isn't even wired in.
- **Fix:** either move the real logic into these files properly, or delete them
  and the corresponding `include_router` calls.
- **Severity: low.**

### 6.8 Hardcoded personal test data in production autocomplete logic
- **Files:** `backend/routers/autocomplete.py:55-56`
  (`AUTOCOMPLETE_PRIORITY = {"DA": ["DANIYAL", "DAVID", "DANA"], ...}`).
- **Why it matters:** a real user's name is hardcoded into the shipped priority
  table for autocomplete suggestions. Every user typing "DA" or "DAN" sees
  "DANIYAL" prioritized. Functionally harmless, but this is leftover
  developer-personal test data that shouldn't ship.
- **Fix:** remove or make data-driven.
- **Severity: low.**

### 6.9 Duplicated JSON-extraction helper
- **Files:** `backend/routers/autocomplete.py:71-81` and
  `backend/routers/sentence_ai.py:39-46` — near-identical `_extract_json_array`,
  and the one in `sentence_ai.py` is unused entirely (dead code, confirmed only
  `_extract_json_object` is called there).
- **Fix:** consolidate into a shared utility module, delete the unused copy.
- **Severity: low.**

### 6.10 `DATABASE_URL` default is a placeholder credential baked into source
- **Files:** `backend/config.py:15-18`
  (`default="postgresql+asyncpg://user:pass@localhost:5432/handflow"`).
- **Why it matters:** not a live leaked secret, but if `DATABASE_URL` is ever unset
  in a real deployment, the app silently attempts to connect to `localhost` with
  garbage credentials instead of failing with a clear "missing required config"
  error.
- **Fix:** remove the default; make `DATABASE_URL` required, fail fast if absent.
- **Severity: low.**

---

## 7. ML pipeline issues

### 7.1 Data leakage in train/test split
- **Files:** `backend/model/train.py:90-103` (`split_data`, plain
  `train_test_split` with no grouping key), `backend/data/extract_landmarks.py:140-165`
  (writes both an original and a horizontally-flipped-mirror row per source image).
- **Why it matters:** `landmarks.csv` has no session/image-identity column, so a
  grouped split isn't even possible with the current schema. Concretely: a source
  image and its mirrored twin are two separate, near-duplicate rows that can land
  on opposite sides of the train/test split. The model can effectively "see" a
  near-copy of a test example during training. This inflates reported val/test
  accuracy — any accuracy number that's ever been quoted from this pipeline should
  be treated as optimistically biased until this is fixed.
- **Fix:** add a source-image/session ID column at extraction time; group-split on
  it (`sklearn.model_selection.GroupShuffleSplit` or similar) so mirrored pairs and
  same-session frames always land together on one side of the split.
- **Severity: high.**
- **Status: FIXED.** `extract_landmarks.py` now writes a `group_id` column,
  shared by a source image's original and mirrored rows. `model/eval_utils.py`'s
  `grouped_stratified_split` uses `sklearn.StratifiedGroupKFold` (stricter than
  a plain `GroupShuffleSplit` — also keeps class balance across the split, not
  just group integrity) so no group ever crosses train/val/test. Verified end to
  end on a real training run: 96.84% test accuracy on a leak-free split (see
  `backend/model/README.md`'s "Latest results" and `backend/model/results.json`).

### 7.2 `nothing` class is structurally broken
- **Files:** `backend/model/train.py:74-88` (routes classes with <10 rows into
  "train only"), raw data at `backend/data/raw/asl_alphabet/.../nothing/` (3,000
  source images).
- **Why it matters:** MediaPipe hand-landmark extraction correctly found no hand in
  99.87% of the `nothing` class images (that's expected behavior — there's no hand
  to detect), leaving only 4 usable training rows for a class the model's output
  layer still allocates a full neuron to. It never appears in validation or test at
  all. This class cannot possibly have been learned meaningfully; any confidence
  the model reports for "nothing" is not backed by real training signal.
- **Fix:** either drop the class from the label set entirely (simplify to 28
  classes) and handle "no hand detected" purely via MediaPipe's own
  no-hand-found signal (which the backend already does upstream — see
  `main.py`'s `hand_count` check), or find a better data source for this class
  (e.g., synthetic negative frames instead of relying on a class that MediaPipe
  will nearly always reject before it even reaches the model).
- **Severity: high.**
- **Status: FIXED.** Went with dropping the class, as suggested. `model/eval_utils.py`'s
  `filter_rare_classes` drops any class with fewer than `MIN_GROUPS_PER_CLASS`
  (30) distinct source images with a successfully-detected hand, prints exactly
  which classes were dropped and why, and `train.py`/`evaluate.py` both call it
  before ever fitting the label encoder — `nothing` never gets a model output
  neuron at all. The last real training run dropped `nothing` (3 usable source
  images) and kept 28 classes, including `del` and `space`, which turned out to
  have plenty of usable data and did not need dropping.

### 7.3 General class imbalance
- **Files:** `backend/data/landmarks.csv` (row counts range 2,457–5,722 across
  the 27 alphabet-adjacent classes, before accounting for the `nothing` collapse
  above).
- **Why it matters:** ~2.3x spread between the smallest and largest usable class.
  `train.py` up-weights only a hardcoded set of `HARD_PAIRS`, not general
  imbalance — classes outside that list get no compensation.
- **Fix:** either use `class_weight`/weighted loss for all classes proportional to
  inverse frequency, or balance via sampling.
- **Severity: medium.**

### 7.4 `TEMPERATURE = 1.5` is an unvalidated magic number
- **Files:** `backend/model/predictor.py:15, 122`, `backend/model/evaluate.py`
  (full file — confirmed zero calibration metrics anywhere in it).
- **Why it matters:** this constant softens every confidence score the model
  reports, and those confidence scores directly gate whether a letter/gesture gets
  confirmed (via the frontend stabilizers' `minConfidence` thresholds). There is no
  expected-calibration-error (ECE) computation, no reliability diagram, no
  temperature-fitting routine anywhere in `evaluate.py` — `1.5` has no documented
  derivation. It could be under-softening (overconfident model, still misfires) or
  over-softening (well-calibrated model, now needlessly hard to confirm anything)
  and nobody would know from what's in this repo.
- **Fix:** fit temperature properly on a held-out (correctly grouped, per §7.1)
  validation set by minimizing NLL; log the resulting ECE before/after in
  `evaluate.py`; commit the derivation, not just the constant.
- **Severity: high.**
- **Status: FIXED.** No hardcoded constant remains anywhere in `predictor.py` or
  `inference.py`. `model/calibration.py:fit_temperature` fits a real scalar
  temperature via LBFGS (Guo et al. 2017) on the validation split only, and
  `train.py` logs and persists ECE before/after in `calibration.json`. Latest
  real run: temperature 1.2425, ECE 0.0116 → 0.0268. `inference.py` loads this
  file at startup with a safe fallback to an uncalibrated temperature (1.0) if
  it's ever missing, rather than a silent guess.

### 7.5 Reproducibility gaps
- **Files:** `backend/model/train.py:35` (seed set for split/init, correct),
  `train.py:121` (`DataLoader(..., shuffle=True)` with no seeded
  `torch.Generator` — batch order and thus exact gradient trajectory is not
  reproducible run-to-run), no split indices ever persisted to disk.
- **Why it matters:** partial credit — the important part (which rows end up in
  train/val/test) is deterministic given a fixed CSV. But nothing records *which*
  rows that was, so if `landmarks.csv` is ever regenerated with slightly different
  extraction parameters, the split silently changes with no audit trail of what
  the currently-shipped model was actually evaluated against.
- **Fix:** persist split row-indices (or a held-out CSV) alongside the checkpoint;
  seed the DataLoader's generator for full reproducibility.
- **Severity: medium.**

### 7.6 Import-path inconsistency breaks training scripts outside one specific CWD
- **Files:** `backend/model/train.py:24` (`from handflow_net import HandFlowNet` —
  unqualified, non-relative), `backend/model/evaluate.py:9-10` (same, plus
  `from train import ...`), contrast with `backend/model/predictor.py:11-12`
  (`from .handflow_net import HandFlowNet` — correctly relative, package-aware).
- **Why it matters:** `train.py`/`evaluate.py` only work if run as flat scripts
  from inside `backend/model/` as the working directory. Running them any other
  way a reasonable person would try (`python backend/model/train.py` from repo
  root, or `python -m backend.model.train`) raises `ModuleNotFoundError`. This is
  exactly the kind of thing that breaks silently on a fresh clone or in CI with a
  different working-directory assumption than whatever the original author's shell
  happened to be in.
- **Fix:** make these relative imports consistent with `predictor.py`, or convert
  to proper `python -m` invocable modules with `if __name__ == "__main__":` guards.
- **Severity: medium.**

### 7.7 Duplicated, fragile "double-nested directory" workaround
- **Files:** `backend/data/download_dataset.py:63-83` (`resolve_train_dir`),
  `backend/data/extract_landmarks.py:86-106` (near-identical copy-pasted
  `resolve_train_dir`).
- **Why it matters:** confirmed the raw extracted dataset genuinely is
  double-nested on disk (`asl_alphabet_train/asl_alphabet_train/{A,B,...}`) because
  of how the Kaggle zip is extracted. Rather than fixing extraction to produce a
  clean single-level directory, two separate files independently work around the
  same artifact with copy-pasted logic.
- **Fix:** fix `unzip_archives()` in `download_dataset.py` to flatten the
  double-nesting at extraction time; delete the duplicated workaround from
  `extract_landmarks.py`.
- **Severity: medium.**

### 7.8 Undocumented Kaggle credential requirement blocks reproducibility
- **Files:** `backend/data/download_dataset.py:17-35, 121, 124`, confirmed absent
  from `backend/requirements.txt` (no `kaggle` package listed) and absent from
  root `README.md` (zero mentions of "kaggle," "dataset," or "download").
- **Why it matters:** regenerating the training data requires a personal Kaggle API
  token (`~/.kaggle/kaggle.json`) that is never mentioned anywhere except as
  print-only runtime instructions inside the script itself — instructions a user
  only sees *after* already trying to run it. There is no documented path from
  "fresh clone" to "have a trained model." Combined with §9.1 (Docker build
  requiring the trained artifact to already exist), this means the entire ML
  pipeline is currently only reproducible by someone who already has the original
  author's local environment.
- **Fix:** document the Kaggle credential setup in the README's setup section
  (not just inline script comments); add `kaggle` to `requirements.txt` or a
  separate `requirements-training.txt`.
- **Severity: high.**

### 7.9 No persisted accuracy/metrics artifact
- **Files:** confirmed absent anywhere in `backend/model/` — no `results.json`,
  `metrics.txt`, or equivalent. `evaluate.py` prints to stdout only.
- **Why it matters:** any accuracy number ever cited about this model (in docs, in
  the UI, in conversation) is currently unverifiable against the actual repo state
  — there's no artifact to check it against, and per §7.1/§7.2, there's good reason
  to be skeptical of whatever it was.
- **Fix:** have `evaluate.py` write a `model/results.json` (accuracy, per-class
  breakdown, confusion matrix data, ECE) alongside the checkpoint on every training
  run, and version it with the model.
- **Severity: medium.**
- **Status: FIXED.** Both `train.py` and `evaluate.py` write `model/results.json`
  on every run via `eval_utils.save_results_json` — test accuracy, best val
  accuracy, full dataset composition (rows kept/dropped, split sizes, split
  method), per-class accuracy, hard-pair accuracy for visually-confusable
  letters, and the calibration summary. Also writes `confusion_matrix.json` /
  `confusion_matrix.png`. `results.json` and `calibration.json` are gitignored
  (auto-regenerated, never hand-edited — see the comment in `.gitignore`); the
  "Latest results" section in `backend/model/README.md` is an explicitly-labeled
  point-in-time snapshot, not a promise, with `results.json` itself as the
  actual source of truth. Latest real run: 96.89% test accuracy, 28 classes.

---

## 8. Privacy/security issues

### 8.1 Full IDOR on saved translation sessions — the top finding of this entire audit
- **Files:** `backend/routers/sessions.py:20` (`SessionCreate.user_id` — plain
  client-supplied string field), `sessions.py:58-67` (`create_session` — writes it
  with no verification), `sessions.py:70-81` (`list_sessions` — takes `user_id` as
  a URL path param, returns up to 20 sessions, zero identity check),
  `sessions.py:84-102` (`delete_session` — takes only a session UUID, **no
  user_id parameter at all**, no ownership check whatsoever), cross-referenced with
  `frontend/src/components/HistoryDrawer.tsx:44-65, 67-86` (sends these requests
  with no `Authorization` header, no Clerk session token — nothing but the raw ID).
- **Why it matters:** this is not a theoretical risk, it's a live, trivial
  exploit. `GET /api/sessions/{any_string}` returns that "user's" full translation
  history for *any* string — no verification the caller is that user, or any user
  at all. `DELETE /api/sessions/{uuid}` deletes any session for anyone who has ever
  seen that UUID (which are returned in list responses, so trivially harvestable).
  Grep across the whole backend confirms there is no auth/JWT-verification
  dependency defined anywhere in the codebase — this isn't a bug in one endpoint,
  it's the absence of an entire layer. This directly breaks PRD requirement 8
  ("save session **if authenticated**") — the feature exists, but "authenticated"
  is never actually checked.
- **Fix (required before this feature touches real data):**
  1. Add a FastAPI dependency that verifies a Clerk-issued JWT (Clerk publishes a
     JWKS endpoint; verify signature + claims server-side) and extracts the
     verified user ID from the token, not from the request body/path.
  2. Change `create_session` to use the verified ID, ignore any client-supplied
     `user_id`.
  3. Change `list_sessions` to only ever return the verified caller's own
     sessions — drop `user_id` as a path parameter entirely, derive it from the
     token.
  4. Change `delete_session` to look up the session, verify `session.user_id ==
     verified_user_id`, and 404/403 otherwise.
  5. Update `HistoryDrawer.tsx` to send `Authorization: Bearer <clerk token>` via
     Clerk's `getToken()`.
- **Severity: blocker.**
- **Status: FIXED.** `backend/auth.py` (new) verifies Clerk session JWTs against
  the instance's JWKS endpoint (`CLERK_JWKS_URL` env var, PyJWT +
  `PyJWKClient`) and returns the verified `sub` claim. `sessions.py` was
  rewritten: `SessionCreate` no longer has a `user_id` field at all;
  `create_session`/`list_my_sessions` (renamed from `list_sessions`, now
  `GET /sessions/me` instead of `GET /sessions/{user_id}`)/`delete_session`
  all require `Depends(require_authenticated_user)` and use only the
  verified id — `delete_session` now checks `session.user_id == user_id`
  and returns 404 (not 403) for both "not yours" and "doesn't exist" to
  prevent id enumeration. `HistoryDrawer.tsx` now calls Clerk's `getToken()`
  and sends `Authorization: Bearer <token>`. Also fixed
  `backend/models/session.py`'s `id` column from the postgres-only `UUID`
  dialect type to SQLAlchemy's portable `Uuid`, so the ownership logic could
  be tested against a real (SQLite, in-memory) database instead of mocking
  the ORM. Covered by `backend/tests/test_auth.py` (8 tests: missing/malformed/
  invalid/expired token, no-subject-claim, unconfigured-JWKS 503, valid-token
  happy path) and `backend/tests/test_sessions_auth.py` (7 tests, against a
  real DB: unauthenticated requests rejected, created sessions are owned by
  the verified caller regardless of what the client sends, list only returns
  the caller's own sessions, cross-user delete returns 404, owner delete
  succeeds, invalid/nonexistent ids handled). 43/43 backend tests pass.
  Note: `create_session` was already unreachable from the shipped UI before
  this fix (grepped — no frontend caller ever called `POST /api/sessions`),
  so the practical exploit surface that mattered was list+delete; both are
  fixed. Still open: `backend/models/session.py`'s §6.6 finding (no real
  `users` table / referential integrity) — the JWT is verified, but nothing
  stops two different Clerk instances or a manually-crafted `CLERK_JWKS_URL`
  misconfiguration from producing overlapping ids; low risk, not addressed
  in this pass.

### 8.2 No authentication on any other endpoint (by design for the anonymous-use
   PRD requirement, but worth stating precisely)
- **Files:** `backend/main.py` (`/ws/translate`), `backend/routers/polish.py`
  (all 4 providers), `backend/routers/autocomplete.py`, `backend/routers/sentence_ai.py`.
- **Why it matters:** this is *intentional and correct* for the translate/polish
  features per the explicit constraint "do not require user login for local
  captioning." Flagging it here not as a bug but as the reason §8.3 (rate limiting)
  is non-optional: an unauthenticated, unlimited endpoint that spends the project's
  own money on every call is a combination that requires *some* abuse control, even
  if that control isn't "require login."
- **Severity: n/a (by design)** — see §8.3 for the actual actionable issue.

### 8.3 Zero rate limiting anywhere, several endpoints spend real money per call
- Cross-reference: see §6.2 for full detail. Restating here because it's a
  security/cost issue, not just a backend-hygiene issue: an unauthenticated actor
  who finds the backend URL can run up the project's Groq bill with no limit, no
  detection, no automatic circuit breaker.
- **Severity: high.**

### 8.4 CORS default only permits `localhost:3000`
- **Files:** `backend/config.py:20-23` (`allowed_origins` default),
  `backend/.env.example:3`.
- **Why it matters:** this is *correct and safe* as a default — it's restrictive,
  not permissive, which is the right failure mode. Flagging because it means, by
  construction, the deployed Vercel frontend origin and (if the Chrome extension is
  ever shipped) `https://meet.google.com` must be manually added to
  `ALLOWED_ORIGINS` in production, and nothing in the repo documents this as a
  required deployment step (see §9). Get this wrong and the entire polish REST
  path silently breaks in production (WebSocket is unaffected — WS upgrades aren't
  subject to CORS the same way).
- **Fix:** document required production `ALLOWED_ORIGINS` value in a deployment
  checklist; consider validating at startup that at least one non-localhost origin
  is configured when `ENVIRONMENT=production`.
- **Severity: medium.**

### 8.5 `torch.load(..., weights_only=False)` — arbitrary deserialization risk
- **Files:** `backend/model/handflow_net.py:75`.
- **Why it matters:** confirmed via pytest's own `FutureWarning` output during this
  session's test runs. `weights_only=False` uses Python's `pickle` under the hood,
  which can execute arbitrary code if the checkpoint file is ever untrusted. Today
  the checkpoint is your own trained artifact, so the immediate risk is low — but
  it's loaded unconditionally with no integrity check (no hash verification), and
  PyTorch itself is flagging this as deprecated or moving to `weights_only=True` by
  default in a future release, meaning this will become a hard error eventually
  regardless.
- **Fix:** switch to `weights_only=True` now (test that it still loads correctly
  given the checkpoint only contains a state dict + simple metadata, which it
  does per `handflow_net.py:66-71` — this should just work), or explicitly
  allowlist the few types actually needed via `torch.serialization.add_safe_globals`.
- **Severity: medium.**

### 8.6 `.pkl` files (pickle) loaded unconditionally at startup
- **Files:** `backend/model/predictor.py:29-32`
  (`pickle.load` for `scaler.pkl` and `label_encoder.pkl`).
- **Why it matters:** same class of risk as 8.5 — pickle deserialization of
  untrusted input is arbitrary code execution. These are your own artifacts today,
  low immediate risk, but worth noting alongside 8.5 as a pattern: this codebase
  loads three separate pickle-family files at startup with zero integrity
  verification (no checksum, no signature).
- **Fix:** lower priority than 8.5 since scikit-learn doesn't offer a
  `weights_only`-style alternative easily, but at minimum document that these
  files must never be sourced from anywhere except your own training pipeline, and
  consider a checksum check at load time.
- **Severity: low.**

### 8.7 No secrets scanning / secret hygiene evidenced
- **Files:** none found containing live secrets (checked `.env.example` files —
  both contain only placeholders, correctly gitignored `.env`/`.env.local` per
  root and frontend `.gitignore`).
- **Why it matters:** flagging as a positive finding, not a problem — `.env` files
  are correctly excluded from git in both root and frontend `.gitignore`. No
  hardcoded API keys found in source. This is one of the few areas of this audit
  with nothing to fix.
- **Severity: none — noted for completeness.**

---

## 9. Deployment issues

### 9.1 Docker build hard-fails without an artifact that's gitignored and
   undocumented to produce
- **Files:** `backend/Dockerfile:14`
  (`RUN ls model/handflow_asl.pth || (echo "ERROR: Model file missing..." && exit 1)`),
  root `.gitignore:12` (`*.pth`).
- **Why it matters:** this is the single biggest reproducibility gap in the whole
  repo. `docker build` on a fresh clone — which is exactly what Railway does on
  every deploy — will fail immediately unless `model/handflow_asl.pth` already
  exists in the build context. It's gitignored, so it's not in the repo. There is
  no documented step anywhere (README, Dockerfile comments, CI config — there is no
  CI config) that produces this file as part of a deploy pipeline. Today this
  presumably works because whoever last deployed had the file locally and it's
  sitting in their working directory outside git. That is not a deployment
  strategy; it's a single point of failure tied to one person's laptop.
- **Fix:** pick one:
  1. Commit the trained model artifact via Git LFS (recommended — it's a stable,
     versioned, ~240KB file, not the 153MB CSV).
  2. Add a build step (CI or a Railway build script) that downloads the model
     from a versioned artifact store (S3, a GitHub release asset, etc.) before
     `docker build`.
  3. Train the model as part of the Docker build itself (not recommended — slow,
     non-deterministic per §7.5, and requires the full raw dataset + Kaggle
     credentials in the build environment).
- **Severity: blocker.**

### 9.2 No CI/CD pipeline at all
- **Files:** confirmed no `.github/` directory anywhere in the repo.
- **Why it matters:** three separate, real test suites exist and pass
  (28 backend pytest tests, 31 frontend vitest tests, extension `tsc`/build
  checks) — and none of them run automatically on push or PR. Every regression
  caught in this session was caught by manually running these suites by hand.
  Nothing stops a broken commit from reaching `main` or being deployed.
- **Fix:** add a GitHub Actions workflow that runs, at minimum: backend pytest,
  frontend `tsc --noEmit` + `lint` + `vitest run` + `build`, extension `tsc` +
  build. Gate merges on it.
- **Severity: high.**

### 9.3 `backend/data/landmarks.csv` (153MB) is untracked but not gitignored
- **Files:** root `.gitignore` (no `landmarks.csv` or `data/*.csv` entry, only
  `data/raw/` is excluded), confirmed via `git status --porcelain` that
  `backend/data/landmarks.csv` shows as untracked (`??`), not ignored.
- **Why it matters:** the raw Kaggle dataset (`data/raw/`) is correctly gitignored,
  but the *derived* 153MB landmarks CSV is not. The very next `git add -A` or
  `git add .` in this repo will stage a 153MB file into history. Once a large
  binary/CSV file is committed to git, removing it later requires history rewriting
  — it's much cheaper to prevent this now than fix it after the fact.
- **Fix:** add `backend/data/landmarks.csv` (or `backend/data/*.csv`) to
  `.gitignore` now, before it's ever committed. If it needs to be shared/versioned,
  use Git LFS or a data-versioning tool, not plain git.
- **Severity: high** (cheap to fix now, expensive to fix after the first commit).
- **Status: FIXED.** Added `backend/data/*.csv` to the root `.gitignore`.

### 9.4 No documented production `ALLOWED_ORIGINS` / deployment checklist
- Cross-reference §8.4. There is no deployment runbook anywhere in the repo — no
  `DEPLOYMENT.md`, no checklist of required environment variables per environment,
  no note that the Chrome extension (if shipped) requires an additional CORS
  origin. The README's "Local Setup" section is the only setup documentation that
  exists, and it's explicitly local-only.
- **Fix:** write a `DEPLOYMENT.md` covering: required env vars per service
  (Vercel, Railway), the CORS origin list needed in production, the model-artifact
  problem (§9.1), and a smoke-test checklist post-deploy.
- **Severity: medium.**

### 9.5 `docker-compose.yml` doesn't include the frontend
- **Files:** `docker-compose.yml:1-18` — defines `backend` and `postgres` only.
- **Why it matters:** minor, but means "local full-stack dev via one command"
  doesn't actually exist; the frontend must always be run separately via
  `npm run dev`. Not a blocker, just an incomplete convenience tool.
- **Fix:** add a `frontend` service, or rename/document this as
  "backend-only compose" so it's not mistaken for full-stack.
- **Severity: low.**

### 9.6 Extension is unverified in any real browser
- **Files:** entire `extension/` package.
- **Why it matters:** this was built and unit-verified (`tsc`, esbuild bundle,
  `node --check` on the output, manifest schema review) but never actually loaded
  into Chrome and tested against a live Google Meet call, because this environment
  has no way to drive a real browser with webcam access. Everything in its own
  README's testing checklist is still unverified. This is already honestly
  documented in `extension/README.md`'s "Known limitations" — restating here so it
  appears in the consolidated risk list rather than only in a sub-package README
  someone might not read.
- **Fix:** manually run through `extension/README.md`'s Google Meet testing
  checklist before treating this as anything beyond a prototype.
- **Severity: medium** (already disclosed, not hidden, but still unverified).

### 9.7 No observability
- **Files:** entire `backend/`, entire `frontend/`.
- **Why it matters:** the only logging strategy anywhere in this codebase is
  `print()` (backend) and `console.log`/`console.error` (frontend). No log levels,
  no structured logging, no request correlation IDs, no error tracking service, no
  metrics export (despite `inference_ms`/`ws_latency_ms` being computed per-frame
  and then just... discarded after being sent to the one client that requested
  them). If something breaks in production, debugging it means reading raw Railway/
  Vercel stdout logs with no filtering, no alerting, and no history beyond
  whatever the platform retains by default.
- **Fix:** minimum viable version: structured logging (`structlog` or Python's
  `logging` module with a JSON formatter) on the backend, replace `print()`
  calls; add Sentry (or equivalent) to both frontend and backend for error
  tracking; consider persisting aggregate `inference_ms` stats somewhere queryable
  instead of only ever returning them per-request.
- **Severity: medium.**

---

## 10. Recommended implementation order

Ordered by "what would actually hurt if skipped," not by ease of implementation.

**Phase 0 — before any real user touches saved-session data (do this first, full stop):**
1. ~~Fix the session IDOR (§8.1) — add real Clerk JWT verification, scope every
   session query/mutation to the verified caller.~~ **DONE.**
2. ~~Add `backend/data/landmarks.csv` to `.gitignore` (§9.3) — five-minute fix,
   prevents an expensive mistake.~~ **DONE.**

**Phase 1 — before the next production deploy:**
3. Fix the Docker build's model-artifact dependency (§9.1) — either Git LFS the
   `.pth` file or add a build step that fetches it. Nothing after this point
   matters if deploys don't reliably work.
4. Add rate limiting to `polish.py`, `autocomplete.py`, `sentence_ai.py` (§6.2,
   §8.3) — this is an open financial exposure right now.
5. Fix silent DB-init-failure-then-serve-traffic-anyway (§6.5) — fail fast
   instead.
6. Add a CI workflow running the three existing test suites (§9.2) — cheap,
   catches everything else on this list from regressing silently going forward.
7. Add frontend error boundaries (§5.1) — one known reachable crash
   (`QuickPhrases.tsx` localStorage write) with zero recovery today.
8. Resolve the `next.config.js`/`.mjs` conflict (§5.2) — determine which is
   actually loaded, restore Strict Mode if it's currently silently off.

**Phase 2 — before claiming the model/latency numbers to users with confidence:**
9. Fix the `nothing` class (§7.2) — either drop it or get real training data
   for it; it's currently a class in name only.
10. Fix train/test split leakage (§7.1) — add a grouping key, re-split, re-evaluate.
11. Validate or refit `TEMPERATURE` with actual calibration metrics (§7.4).
12. Persist `evaluate.py` output as a versioned `results.json` (§7.9) so accuracy
    claims are checkable going forward.
13. Document the Kaggle credential requirement (§7.8) so the training pipeline is
    reproducible by someone other than its original author.

**Phase 3 — hygiene, do opportunistically alongside other work:**
14. Strip/gate hot-path `console.log`/`print` calls (§5.3, and `main.py:92`).
15. Add a database migration tool (§6.4) before the schema needs its first change.
16. Centralize the scattered `API_URL` fallback pattern (§5.9).
17. Delete dead files: `ollama_proxy.py`, `health.py`/`translate.py` stubs (§6.7),
    `ASLAIcon` (§5.10), duplicated `_extract_json_array` (§6.9).
18. Remove the hardcoded personal name in `autocomplete.py` (§6.8).
19. Add observability (§9.7) — structured logging + error tracking, whenever
    there's room to do it properly rather than bolted on under pressure.
20. Write `DEPLOYMENT.md` (§9.4) capturing the CORS/env-var requirements so this
    knowledge isn't only in one person's head.

**Explicitly not urgent, don't let anyone talk you into prioritizing these over
the above:** the extension's real-browser verification (§9.6, already honestly
disclosed as a prototype), `MetricsPanel`/`ASLReference` performance polish
(§5.6, §5.7), and general code-duplication cleanup between `frontend/src/lib` and
`extension/src/shared` (a real but low-urgency maintainability cost, not a
correctness or security issue).
