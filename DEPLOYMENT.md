# Deploying HANDFLOW

Two independently deployable pieces:

- **Backend** (`backend/`) — FastAPI + WebSocket + PyTorch inference + Postgres. Ships as a Docker image (`backend/Dockerfile`), designed for Railway (`backend/railway.json`) but runs anywhere that can run a container and reach Postgres.
- **Frontend** (`frontend/`) — Next.js App Router. Designed for Vercel; no server-side state of its own.

Nothing else needs deploying. The Chrome extension prototype in `extension/` is not part of this — see its own README; it's an untested prototype, not a shipped product surface.

## 1. Prerequisites

- A Clerk application (clerk.com) if you want sign-in and saved sessions. HANDFLOW runs without one — translation, word building, and AI polish all work signed out — but session save/history is disabled until Clerk is configured on both frontend and backend.
- A Postgres database (Railway's Postgres plugin is the path of least resistance) — only needed for saved sessions, same as above.
- A Groq API key (console.groq.com) for the default AI polish provider. Users can also bring their own Groq/Gemini/Anthropic key, or run Ollama locally — those don't need anything from you.

## 2. Backend

### Required environment variables

See `backend/.env.example` for the full annotated list. Summary:

| Variable | Required? | Notes |
|---|---|---|
| `ENVIRONMENT` | Recommended | Set to `production`. Without it, the app defaults to `development`, which only warns (rather than refuses to start) on broken config like a placeholder `DATABASE_URL`. |
| `DATABASE_URL` | Only for saved sessions | `postgresql+asyncpg://...`. If unset, translation/polish still work; `/api/sessions/*` returns 503. |
| `GROQ_API_KEY` | Recommended | Powers the default AI polish path. Without it, polish falls back to a local heuristic (still functional, lower quality). |
| `ALLOWED_ORIGINS` | Required | Comma-separated list of frontend origins allowed by CORS. **Must include your deployed frontend's real URL** — the default is `http://localhost:3000` and will reject your production frontend if left unchanged. |
| `CLERK_JWKS_URL` | Only for saved sessions | From the Clerk dashboard: API Keys → Show JWT public key. Without it, `/api/sessions/*` returns 503; nothing else is affected. |
| `LOG_LEVEL` | Optional | `INFO` default. |
| `LOG_FORMAT` | Optional | `text` (human-readable) or `json` (structured, for log aggregators). |
| `MODEL_PTH_URL` | Required for real predictions | Direct-download URL for `handflow_asl.pth`. Without it (and no local file), the backend refuses to start — see "Model artifacts" below. |
| `MODEL_SCALER_URL` | Required for real predictions | Direct-download URL for `scaler.pkl`. |
| `MODEL_LABEL_ENCODER_URL` | Required for real predictions | Direct-download URL for `label_encoder.pkl`. |
| `MODEL_CALIBRATION_URL` | Optional | Direct-download URL for `calibration.json`. Missing it just means uncalibrated (but still correct) confidence scores. |
| `ENABLE_DETR_GESTURE_ENGINE` | Optional, default `false` | Enables the optional DETR Enhanced Gesture Engine runtime. This alone is not enough to accept frames. |
| `ENABLE_FRAME_INFERENCE` | Optional, default `false` | Privacy-critical switch. When true, the backend may accept raw camera frames for DETR inference after explicit frontend opt-in. Leave false unless the privacy notice/consent flow is deployed. |
| `DETR_MODEL_BUNDLE_PATH` | Required only when DETR is enabled | Path to an exported `.pt` bundle from `backend/ml/detr_gesture/export_model.py`. The same-name `.json` class map must exist beside it. |
| `DETR_EVALUATION_REPORT_PATH` | Required only when DETR is enabled | Path to `evaluation_report.py` output. DETR reports unavailable without it. |
| `DETR_CONFIDENCE_THRESHOLD` | Optional | Overrides the evaluation report's recommended confidence threshold. Leave unset unless you have a measured reason to change it. |
| `DETR_SHIPPABLE_CLASSES` | Required only after DETR passes real evaluation | Comma-separated narrowing of `classes_safe_to_ship`. It can remove classes from exposure, never add experimental classes. Current production recommendation: expose no DETR classes. |

With `ENVIRONMENT=production`, startup **aborts** (not just warns) if `ALLOWED_ORIGINS` is empty or `DATABASE_URL` is still the placeholder — see `backend/config.py:validate_settings`. This is intentional: a broken CORS config isn't a degraded mode, it's every request failing silently until someone notices.

### Model artifacts

`backend/model/handflow_asl.pth`, `scaler.pkl`, `label_encoder.pkl`, and
`calibration.json` are **not** committed to the repo — this repo has
essentially no commit history beyond the initial scaffold, so a fresh
`git clone` has none of them, and `docker build` used to hard-fail
immediately as a result (the #1 deployment blocker before this was fixed).

Instead, `backend/model/download_model.py` fetches them from a
persistent URL at both build time (best-effort — doesn't fail the build
if the URLs aren't set yet, so an image stays buildable in CI before
secrets exist) and container-start time (required — the server refuses
to start if `handflow_asl.pth`, `scaler.pkl`, or `label_encoder.pkl` are
still missing after that final attempt). `calibration.json` is the one
optional artifact: `model/inference.py` falls back to an uncalibrated
temperature if it's absent, so leaving `MODEL_CALIBRATION_URL` unset is
a supported, fully-functional configuration, not a broken one.

**To get artifacts to point these URLs at:**

1. Run `model/train.py` locally (needs the training dataset — see the
   Kaggle setup below) to produce fresh artifacts in `backend/model/`.
2. Upload `handflow_asl.pth`, `scaler.pkl`, `label_encoder.pkl`, and
   `calibration.json` to a persistent host you control — a GitHub
   Release's asset URLs, an S3/R2 bucket with public read access, or a
   HuggingFace Hub model repo all work, as long as the URL is a direct
   file download, not a page requiring auth or JavaScript.
3. Set `MODEL_PTH_URL` / `MODEL_SCALER_URL` / `MODEL_LABEL_ENCODER_URL` /
   `MODEL_CALIBRATION_URL` in Railway (or wherever you deploy) to those
   URLs.

If you already have artifact files sitting locally in `backend/model/`
(e.g. from following the steps above once already), `download_model.py`
skips downloading anything it finds already present — it never
overwrites a local file, even if a URL is also configured.

### Kaggle setup for training

`model/train.py` needs a labeled hand-landmark dataset. `data/download_dataset.py` pulls this from Kaggle:

1. Create a free account at [kaggle.com](https://kaggle.com).
2. Get an API token: Account settings → API → "Create New Token" — this downloads `kaggle.json`.
3. Place it at `~/.kaggle/kaggle.json` and restrict its permissions: `chmod 600 ~/.kaggle/kaggle.json`.
4. Run the full pipeline from `backend/`:

   ```bash
   python data/download_dataset.py
   python data/extract_landmarks.py
   python model/train.py
   ```

   This produces `handflow_asl.pth`, `scaler.pkl`, `label_encoder.pkl`, and
   `calibration.json` in `backend/model/` — see `backend/model/README.md`
   for what each step actually does and the real, measured accuracy of
   the last training run.

### Deploying to Railway

1. Create a new Railway project, point it at this repo with root directory `backend/`.
2. Railway picks up `backend/railway.json` automatically (Dockerfile build, `/health` healthcheck path, restart-on-failure, and the `python model/download_model.py && uvicorn ...` start command that fetches model artifacts before the server starts).
3. Add a Postgres plugin if you want saved sessions; Railway injects `DATABASE_URL` in its own format — rewrite it to the `postgresql+asyncpg://` scheme SQLAlchemy's async driver expects (Railway's default is often `postgresql://`).
4. Set the environment variables from the table above in Railway's dashboard, **including `MODEL_PTH_URL` / `MODEL_SCALER_URL` / `MODEL_LABEL_ENCODER_URL`** — without these, the deploy will build successfully but the container will fail to start (see "Model artifacts" below).
5. Deploy. Confirm `https://<your-backend>.up.railway.app/health` returns `"status": "ok"` with `model_loaded: true`.
6. Run migrations against the production database: `railway run alembic upgrade head` (or connect a Railway shell and run `alembic upgrade head` from `backend/`), ideally *before* the app's first boot against that database. The app also calls `Base.metadata.create_all()` on startup as a zero-setup fallback for a brand-new database, but that only creates missing tables — it never applies an incremental schema change. If the app already booted against this database before you run migrations, `alembic upgrade head` will fail with `DuplicateTableError` (create_all already made the tables); run `alembic stamp head` once to reconcile, then `upgrade head` works normally from then on. See `backend/migrations/README`.

### Database setup

For production saved sessions:

1. Create Railway Postgres.
2. Set backend `DATABASE_URL` to the async SQLAlchemy form:

   ```text
   postgresql+asyncpg://USER:PASSWORD@HOST:PORT/DATABASE
   ```

3. Migrations now run automatically on every backend startup (`alembic
   upgrade head`, applied in main.py's lifespan before the server accepts
   traffic) — nothing to do for a brand-new Railway Postgres addon. Running
   it by hand from `backend/` first is still useful to verify against a
   real connection before deploying:

   ```bash
   alembic upgrade head
   ```

   One exception: if this database already has tables from a version of
   this app that predates automatic migrations (i.e. `create_all()` built
   them with no `alembic_version` table), automatic upgrade will fail with
   `DuplicateTableError` on every startup — logged as a warning, not
   fatal, but migrations silently never apply. Fix once, per database:
   `alembic stamp head` (see `backend/migrations/README`).

4. Check `/health`. `database_available: true` means save/history/detail/delete endpoints can use the database. If false, translation and AI polish still run, but `/api/sessions/*` returns 503 by design.

The reproducible schema source is `backend/migrations/versions/`, not
`create_all()`. `create_all()` only exists as a local zero-setup fallback,
applied after Alembic and made a no-op by Alembic already having created
the same tables.

### CORS setup

Set backend `ALLOWED_ORIGINS` to every frontend origin that should call the
API:

```text
ALLOWED_ORIGINS=https://your-app.vercel.app,https://handflow.yourdomain.com
```

Do not use `*` in production. The backend runs with credentials enabled
for authenticated session routes, so wildcard origins are rejected by
startup validation in production.

### Clerk setup

Frontend:

```text
NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY=pk_live_...
CLERK_SECRET_KEY=sk_live_...
```

Backend:

```text
CLERK_JWKS_URL=https://<your-clerk-instance>.clerk.accounts.dev/.well-known/jwks.json
```

If Clerk is not configured, HANDFLOW still translates and polishes text,
but saved sessions are unavailable and session endpoints return 503/401
instead of accepting unverified requests.

### AI provider setup

- Default Groq requires backend `GROQ_API_KEY`.
- User Groq/Gemini/Anthropic keys are stored only in the user's browser and sent only for the selected polish request. The backend does not store them.
- Ollama local mode is local-only. The deployed backend cannot and should not reach a user's `localhost`; the frontend calls `http://localhost:11434` directly from the user's browser.

### Optional DETR Enhanced Gesture Engine

DETR is disabled by default and remains opt-in/gated separately from the
production landmark pipeline. The normal Spelling Mode and default
Gesture Mode continue to send landmarks only. DETR frame inference has a
different privacy profile because it sends individual camera frames to
the backend after user opt-in.

Do **not** enable DETR unless `evaluation_report.py` has passed for the
bundle you are deploying. If the evaluation report says production
readiness failed, keep the flags off or expose only the explicitly
evaluated safe subset for guarded testing.

Current status: DETR is implemented but production-disabled. The July
2026 proxy-negative run validates the evaluation pipeline, but it is not
real-world webcam validation and therefore does not unblock production.
Safe exposed production DETR gestures are currently **none**. `thank_you`
is only a local/demo experimental candidate; `hello` and `i_love_you`
need more real labeled examples, and `stop`, `good`, and `okay` have no
test support.

Required backend variables for DETR:

| Variable | Required value / guidance |
|---|---|
| `ENABLE_DETR_GESTURE_ENGINE` | Must be `true` to enable the DETR runtime. |
| `ENABLE_FRAME_INFERENCE` | Must be `true` to allow the backend to accept frame bytes. This is the privacy-critical switch. |
| `DETR_MODEL_BUNDLE_PATH` | Filesystem path to the exported `.pt` model bundle that was evaluated. |
| `DETR_EVALUATION_REPORT_PATH` | Filesystem path to the matching `report.json` generated by `evaluation_report.py`. Required by the backend availability gate. |
| `DETR_CONFIDENCE_THRESHOLD` | Optional override. If unset, the backend uses the evaluation report's recommended threshold. |
| `DETR_SHIPPABLE_CLASSES` | Comma-separated class allowlist. This can only narrow `classes_safe_to_ship`; it cannot expose experimental classes. |

Both feature flags must be true. Setting only
`ENABLE_DETR_GESTURE_ENGINE=true` is not enough; `/api/recognition/detr/frame`
still returns `503` until `ENABLE_FRAME_INFERENCE=true` is also set.

Example guarded subset after a future real evaluation passes:

   ```text
   DETR_SHIPPABLE_CLASSES=<only-real-evaluated-safe-classes>
   ```

The backend exposes DETR as available only when those conditions pass.
The frame endpoint filters every DETR detection to the evaluated allowlist
before returning it. Experimental classes such as `stop`, `good`, and
`okay` remain hidden until a future real evaluation report marks them
safe. Do not set `DETR_SHIPPABLE_CLASSES` for production from proxy-only
results.

Privacy implication: enabling `ENABLE_FRAME_INFERENCE` means individual
camera frames are sent to the backend for inference after the user opts
in through the in-app Enhanced Gesture Engine notice. Frames are processed
in memory for one prediction and are not logged or persisted, but this is
still a different privacy mode from Spelling Mode and default Gesture
Mode, which send landmarks only.

Warning: do **not** use SignDETR pretrained weights as if they are
original HANDFLOW weights. The SignDETR project by Nick Renotte is
credited in `THIRD_PARTY_NOTICES.md`; it does not endorse HANDFLOW, and
third-party pretrained weights must not be represented as project-trained
HANDFLOW/SIGNIFY artifacts.

#### Deploying a DETR model bundle

1. Collect/label data under `backend/ml/detr_gesture/`.
2. Train the detector:

   ```bash
   cd backend/ml/detr_gesture
   python train.py --epochs 80 --batch-size 8 --lr 1e-5 --save-every 10
   ```

3. Evaluate the best checkpoint, including the negative split:

   ```bash
   python validate_dataset.py --split train
   python validate_dataset.py --split test
   python validate_dataset.py --split negative
   python evaluate.py --checkpoint runs/<train_run>/best.pt --split test
   python evaluation_report.py --run-dir runs/<eval_run>
   ```

4. Export only if at least one class passes the ship gates:

   ```bash
   python export_model.py --checkpoint runs/<train_run>/best.pt
   ```

   The export produces a `.pt` bundle and a same-name `.json` class-map
   sidecar. Keep both together.

5. Deploy the bundle by either:

   - baking the `.pt` and `.json` files into the backend image, or
   - uploading them to persistent storage and downloading them during
     deploy/startup before the API serves traffic.

6. Deploy the matching `report.json` from `evaluation_report.py`.
7. Set `DETR_MODEL_BUNDLE_PATH`, `DETR_EVALUATION_REPORT_PATH`, and
   `DETR_SHIPPABLE_CLASSES` only to the real-evaluated safe subset. If
   the only passing negatives are proxy/synthetic, do not enable
   production DETR.
8. Enable both flags only after the files and report are present:

   ```text
   ENABLE_DETR_GESTURE_ENGINE=true
   ENABLE_FRAME_INFERENCE=true
   ```

#### DETR verification commands

Capabilities should report DETR availability and the evaluated class
summary:

```bash
curl https://<backend-domain>/api/recognition/capabilities
```

If implemented/enabled, the evaluation endpoint should return model
version, trained classes, shippable classes, threshold, evaluation date,
negative false-positive rate, and limitations:

```bash
curl https://<backend-domain>/api/recognition/detr/evaluation
```

Only test frame inference after both flags are enabled and the frontend
privacy/consent flow is deployed. Send a raw JPEG body:

```bash
curl -X POST https://<backend-domain>/api/recognition/detr/frame \
  -H "Content-Type: image/jpeg" \
  --data-binary @sample-frame.jpg
```

The response should include only allowlisted shippable gestures. If the
model emits experimental classes, the backend filters them out before the
frontend sees them.

#### DETR rollback

Rollback is immediate and does not require removing model files:

```text
ENABLE_FRAME_INFERENCE=false
ENABLE_DETR_GESTURE_ENGINE=false
```

Set `ENABLE_FRAME_INFERENCE=false` first if you need to stop frame upload
immediately. With either flag false, `/api/recognition/detr/frame`
returns `503` and the frontend should show the Enhanced Gesture Engine as
unavailable.

### Running it anywhere else

```bash
cd backend
docker build -t handflow-backend .
docker run -p 8000:8000 --env-file .env handflow-backend
```

**On Apple Silicon (M-series Macs):** `mediapipe==0.10.20`'s Linux
wheel only goes up to 0.10.18 for arm64 — a plain `docker build` on an
M-series Mac fails on `pip install` with "No matching distribution
found." This is not a broken dependency pin; the wheel genuinely exists
for `linux/amd64` (what Railway actually builds/runs on), so build for
that platform explicitly instead:

```bash
docker build --platform linux/amd64 -t handflow-backend .
```

This runs under emulation locally (slower, but correct) — Railway itself
builds natively for amd64 and is unaffected. Verified end-to-end: image
builds, boots, connects to a real Postgres container, and serves
`/health`, `/api/polish/*`, and `/ws/translate` correctly under this
platform flag.

Or without Docker, for local development:

```bash
cd backend
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

`docker-compose.yml` at the repo root brings up the backend plus a local Postgres for full local testing (`docker compose up`).

## 3. Frontend

### Required environment variables

See `frontend/.env.example`:

| Variable | Required? | Notes |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | Required | Your deployed backend's base URL, e.g. `https://handflow-backend.up.railway.app`. |
| `NEXT_PUBLIC_WS_URL` | Required | Your deployed backend's WebSocket URL, e.g. `wss://handflow-backend.up.railway.app/ws/translate`. **Must be `wss://`, not `ws://`, on a real deployment** — browsers block insecure WebSocket connections from an HTTPS page. |
| `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY` | Only for sign-in | If unset, the whole app runs signed-out-only: no `ClerkProvider`, no sign-in button, no save/history UI. This is a supported mode, not a broken one. |
| `CLERK_SECRET_KEY` | Only for sign-in | Server-side Clerk key, used by `src/middleware.ts`. |

### Deploying to Vercel

1. Import the repo, set the root directory to `frontend/`.
2. Set the environment variables above in Vercel's project settings.
3. Deploy. Vercel auto-detects the Next.js build (`next build`) — no config file needed.
4. Once deployed, go back to the backend's `ALLOWED_ORIGINS` and add the Vercel URL, then redeploy the backend — otherwise every API/WS call from the live frontend will fail CORS.

### WebSocket URL setup

For local development:

```text
NEXT_PUBLIC_WS_URL=ws://localhost:8000/ws/translate
```

For Vercel production:

```text
NEXT_PUBLIC_WS_URL=wss://your-backend.railway.app/ws/translate
```

Use `wss://` from an HTTPS frontend. Browsers block insecure `ws://`
connections from deployed HTTPS pages.

## 4. Post-deploy verification

Run through this after every deploy, not just the first one:

1. `GET /health` on the backend returns `200` with `model_loaded: true`. If `false`, check the backend's startup logs — the model failed to load and predictions will silently return empty results.
2. Load the deployed frontend. Grant webcam access. Confirm the video feed shows live hand tracking (skeleton overlay) — this confirms MediaPipe loaded and the WebSocket connected (check the browser console for WS errors if not).
3. Spell a short word letter-by-letter, confirm it appears in the word/sentence builder.
4. Click Polish with at least 2 words in the sentence. Confirm it returns polished text (or a clear error toast if no `GROQ_API_KEY` is configured — this is expected, not a bug).
5. If Clerk is configured: sign in, build a sentence, click Save, confirm a toast confirms success, then open history and confirm the session appears.
6. If Clerk is configured: sign out (or open in a private window) and confirm the Save button and history drawer are both absent — no auth-related console errors.
7. Disconnect the backend (or block the WS URL) and confirm the frontend shows the "lost connection" banner instead of silently failing.

### Build verification commands

Run these before shipping a deploy branch:

```bash
cd frontend
npm run build
npm test
npm run lint
npx tsc --noEmit

cd ../backend
PYTHONPYCACHEPREFIX=/tmp/handflow-pycache venv/bin/python -m pytest
PYTHONPYCACHEPREFIX=/tmp/handflow-pycache venv/bin/python -m py_compile main.py routers/health.py routers/translate.py routers/polish.py routers/sessions.py

cd ..
docker build --platform linux/amd64 -t handflow-backend ./backend
```

Local backend smoke test:

```bash
cd backend
./run.sh
curl http://localhost:8000/health
```

Docker smoke test:

```bash
docker run --rm -p 8000:8000 \
  -e ENVIRONMENT=development \
  -e DATABASE_URL=postgresql+asyncpg://user:pass@localhost:5432/handflow \
  -e ALLOWED_ORIGINS=http://localhost:3000 \
  -e MODEL_PTH_URL=https://... \
  -e MODEL_SCALER_URL=https://... \
  -e MODEL_LABEL_ENCODER_URL=https://... \
  handflow-backend
```

If the model artifacts were already present in `backend/model/` when the
image was built, they're baked in and the `MODEL_*_URL` vars above aren't
needed for this smoke test — `download_model.py` skips downloading
anything it finds already present. They're only required if you're
testing the actual "fresh clone, no local artifacts" path, or deploying
somewhere that never had them locally to begin with.

## 5. Known limitations — read before treating this as a scaling-ready deployment

- **Rate limiting is in-memory and per-process** (`slowapi`'s default storage). It works correctly for a single backend instance. If you ever run multiple backend replicas behind a load balancer, each replica enforces its own separate limit — a client could get up to `N × replica_count` requests through. Fine for a single Railway instance; not fine at real scale without swapping in Redis-backed storage.
- **No WebSocket origin allowlist.** CORS middleware protects the HTTP API, but the `/ws/translate` WebSocket handshake itself doesn't check the `Origin` header. Anyone who has your backend's WS URL can connect and send frames. Low risk today (no sensitive data flows over it, and a misuse only costs you inference compute), but worth knowing.
- **Alembic migrations now run automatically on every startup** (`alembic upgrade head`, before the server accepts traffic — see `backend/migrations/README`). `create_all()` still runs right after as a no-op fallback for fresh local/dev databases; it does not replace migrations as the schema source of truth. One caveat: a database that already has tables from before automatic migrations existed (built by `create_all()`, no `alembic_version` table) will fail the automatic upgrade with `DuplicateTableError` on every startup until you run `alembic stamp head` once against it.
- **Ollama is local-only.** It works only when the user's browser can reach `http://localhost:11434` on that user's own machine. It will not work from Railway to a user's laptop, and that is intentional.
- **No CDN/caching layer** in front of the backend. Every request, including static-ish ones like `/health`, hits the live process directly. Not a problem at demo scale.

## 6. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Frontend loads but API calls fail with CORS errors | Backend `ALLOWED_ORIGINS` does not include the Vercel URL | Add exact `https://...vercel.app` origin and redeploy backend |
| WebSocket fails only in production | `NEXT_PUBLIC_WS_URL` uses `ws://` or points at localhost | Use `wss://<railway-domain>/ws/translate` |
| Container won't start / crash-loops on deploy | `MODEL_PTH_URL`/`MODEL_SCALER_URL`/`MODEL_LABEL_ENCODER_URL` unset and no local artifacts baked into the image | Check the deploy logs for `[model] FATAL: required artifacts missing` — set the missing `MODEL_*_URL` variable(s) |
| `/health` has `model_loaded: false` but the container is running | Artifacts downloaded/present but corrupt, truncated, or incompatible with the current `HandFlowNet` class | Check startup logs for the real load error (`predictor.load_error`); re-download or re-train and re-upload the artifact |
| `/health` has `database_available: false` | Bad `DATABASE_URL`, DB asleep/down, wrong scheme | Use `postgresql+asyncpg://...`, confirm Railway Postgres is running, run migrations |
| Save/history returns 503 | DB or Clerk JWKS unavailable | Check `DATABASE_URL`, `CLERK_JWKS_URL`, and `/health` |
| Polish returns local fallback/error | Missing/invalid provider key or provider timeout | Set `GROQ_API_KEY` for default provider, or enter a valid user key in AI Settings |
| Ollama says not running | Browser cannot reach local Ollama | Install/start Ollama locally and ensure `http://localhost:11434/api/tags` works on the user's machine |
| Enhanced Gesture Engine is unavailable in the frontend | Backend capabilities reports DETR unavailable | Check `/api/recognition/capabilities`; both DETR flags must be true and bundle/report paths must exist |
| DETR says model bundle missing | `DETR_MODEL_BUNDLE_PATH` points at a missing `.pt` file | Upload/bake the exported bundle, keep the sidecar `.json` beside it, and update the path |
| DETR says class map missing | The exported `.json` sidecar is missing or separated from the `.pt` bundle | Deploy the same-name `.json` file next to the `.pt` bundle |
| DETR says evaluation report missing | `DETR_EVALUATION_REPORT_PATH` points at no `report.json` | Run `evaluation_report.py`, deploy the matching report, and update the path |
| DETR frame endpoint returns 503 with frame inference disabled | `ENABLE_FRAME_INFERENCE=false` | Enable only after privacy notice/consent is deployed, or leave disabled intentionally |
| A trained DETR class does not appear in the frontend | It is experimental or not in `DETR_SHIPPABLE_CLASSES` | This is expected. Only classes in `classes_safe_to_ship` and the env allowlist are exposed |
| Railway build fails on MediaPipe from an M-series local build | Linux arm64 wheel mismatch | Build with `--platform linux/amd64`; Railway builds/runs amd64 |
