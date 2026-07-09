# HANDFLOW Deployment Checklist

Use this checklist for the portfolio deployment from GitHub:

```text
https://github.com/daniy4i/handflow
```

The deployed product has two independently deployed surfaces:

- Backend: Railway, root directory `backend`
- Frontend: Vercel, root directory `frontend`

DETR must remain disabled for the portfolio release:

```text
ENABLE_DETR_GESTURE_ENGINE=false
ENABLE_FRAME_INFERENCE=false
```

## Preflight

- Confirm the release branch or `main` includes the portfolio release commits.
- Confirm `extension/` is untracked and not part of the release.
- Confirm no local datasets, runs, exports, model checkpoints, cache files, `.env` files, `.next/`, or `node_modules/` are staged or committed.
- Confirm model artifacts are hosted at direct-download URLs before deploying the backend.

## Railway Backend

Create a Railway service from the GitHub repo and set:

```text
Root directory: backend
```

Railway should use `backend/Dockerfile` and `backend/railway.json`.

Required or recommended backend environment variables:

```text
ENVIRONMENT=production
ALLOWED_ORIGINS=https://<your-vercel-domain>
MODEL_PTH_URL=https://<direct-download>/handflow_asl.pth
MODEL_SCALER_URL=https://<direct-download>/scaler.pkl
MODEL_LABEL_ENCODER_URL=https://<direct-download>/label_encoder.pkl
MODEL_CALIBRATION_URL=https://<direct-download>/calibration.json
GROQ_API_KEY=<groq-api-key>
ENABLE_DETR_GESTURE_ENGINE=false
ENABLE_FRAME_INFERENCE=false
```

Optional backend variables for saved sessions:

```text
DATABASE_URL=postgresql+asyncpg://USER:PASSWORD@HOST:PORT/DATABASE
CLERK_JWKS_URL=https://<your-clerk-instance>.clerk.accounts.dev/.well-known/jwks.json
```

Notes:

- `MODEL_CALIBRATION_URL` is optional; confidence falls back to the uncalibrated path if it is unset.
- `DATABASE_URL` and `CLERK_JWKS_URL` are required only for saved sessions and history.
- Railway may provide a `postgresql://...` database URL. Convert it to `postgresql+asyncpg://...`.
- Do not set wildcard CORS origins in production.

Backend verification:

```bash
curl https://<backend-domain>/health
```

Expected result:

- HTTP `200`
- `"status": "ok"`
- `"model_loaded": true`

## Vercel Frontend

Create a Vercel project from the GitHub repo and set:

```text
Root directory: frontend
```

Required frontend environment variables:

```text
NEXT_PUBLIC_API_URL=https://<backend-domain>
NEXT_PUBLIC_WS_URL=wss://<backend-domain>/ws/translate
```

Optional frontend variables for sign-in, save, and history:

```text
NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY=<clerk-publishable-key>
CLERK_SECRET_KEY=<clerk-secret-key>
```

After Vercel deploys, copy the Vercel production URL into backend `ALLOWED_ORIGINS`, then redeploy the Railway backend.

## Post-Deploy Smoke Tests

- Backend `/health` returns `200` and `model_loaded: true`.
- Frontend opens from the Vercel URL.
- Demo Mode works without camera permission.
- AI polish works, or shows a clear missing-key/provider fallback.
- Live Spelling Mode opens the camera and shows hand tracking.
- Rule Gesture Mode works with the shipped rule gestures.
- DETR appears disabled or evaluation-gated.
- No `/api/recognition/detr/frame` requests are sent while both DETR flags are false.
- If Clerk is configured, save a session and confirm it appears in history.
- If Clerk is not configured, confirm save/history are unavailable without auth errors.

## Common Errors

| Symptom | Likely cause | Fix |
|---|---|---|
| Frontend CORS errors | Backend `ALLOWED_ORIGINS` does not include the Vercel URL | Add the exact `https://...vercel.app` origin and redeploy backend |
| WebSocket fails in production | `NEXT_PUBLIC_WS_URL` uses `ws://` or localhost | Use `wss://<backend-domain>/ws/translate` |
| Backend crash-loops | Model artifact URLs are missing or invalid | Set `MODEL_PTH_URL`, `MODEL_SCALER_URL`, and `MODEL_LABEL_ENCODER_URL` to direct-download URLs |
| `/health` has `model_loaded: false` | Model files are corrupt or incompatible | Re-upload artifacts from a verified training run |
| `/health` has `database_available: false` | Bad database URL or database unavailable | Use `postgresql+asyncpg://...` and verify Railway Postgres is running |
| Save/history returns 503 | Database or Clerk JWKS is unavailable | Set `DATABASE_URL` and `CLERK_JWKS_URL`, then check `/health` |
| AI polish falls back locally | Missing backend `GROQ_API_KEY` or provider timeout | Set `GROQ_API_KEY`, or use a supported user-provided key |
| DETR appears enabled | DETR flags or deployed env are wrong | Set `ENABLE_FRAME_INFERENCE=false` and `ENABLE_DETR_GESTURE_ENGINE=false`, then redeploy |
| DETR frame requests appear in network logs | Frontend/backend DETR gating is misconfigured | Keep both DETR flags false and verify the Enhanced Gesture Engine is unavailable |

## Manual Deploy Steps

Railway:

1. Import `https://github.com/daniy4i/handflow`.
2. Set root directory to `backend`.
3. Add the backend environment variables listed above.
4. Keep both DETR flags false.
5. Deploy and verify `https://<backend-domain>/health`.

Vercel:

1. Import `https://github.com/daniy4i/handflow`.
2. Set root directory to `frontend`.
3. Add `NEXT_PUBLIC_API_URL` and `NEXT_PUBLIC_WS_URL`.
4. Add Clerk variables only if sign-in/save/history should be enabled.
5. Deploy.
6. Add the Vercel URL to backend `ALLOWED_ORIGINS`.
7. Redeploy the backend and run the smoke tests above.

Portfolio release values:

```text
Vercel frontend: https://handflow-rho.vercel.app
Render backend: https://handflow-37xt.onrender.com
NEXT_PUBLIC_API_URL=https://handflow-37xt.onrender.com
NEXT_PUBLIC_WS_URL=wss://handflow-37xt.onrender.com/ws/translate
```

If Vercel shows a 404 after deploy, first verify the project dashboard's
Root Directory is exactly `frontend`. The root `vercel.json` also contains
a monorepo fallback build command for repo-root deployments, but the
preferred Vercel project setting remains Root Directory `frontend`.
