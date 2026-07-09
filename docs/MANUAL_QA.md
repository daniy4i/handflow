# HANDFLOW / SIGNIFY Hybrid Manual QA Checklist

Date: `YYYY-MM-DD`

Build / commit: `________________`

Tester initials: `____`

Environment:

- Frontend URL: `________________`
- Backend URL: `________________`
- Browser / version: `________________`
- Camera device: `________________`
- Backend flags:
  - `ENABLE_DETR_GESTURE_ENGINE=____`
  - `ENABLE_FRAME_INFERENCE=____`
  - `DETR_SHIPPABLE_CLASSES=________________`

Use this checklist before demos, public deploys, or any change touching
recognition, privacy, sessions, AI polish, or deployment config.

## Pass / Fail Summary

| Area | Pass | Fail | Notes |
|---|---:|---:|---|
| Spelling Mode | `__` | `__` |  |
| Rule Gesture Mode | `__` | `__` |  |
| Enhanced Gesture Engine disabled | `__` | `__` |  |
| Enhanced Gesture Engine enabled | `__` | `__` |  |
| Demo Mode | `__` | `__` |  |
| Privacy | `__` | `__` |  |
| Sessions | `__` | `__` |  |
| AI polish | `__` | `__` |  |
| Failure cases | `__` | `__` |  |
| Final demo path | `__` | `__` |  |

## 1. Spelling Mode

Expected: Spelling Mode uses landmark-only recognition. No raw frames are
sent for inference.

| Check | Pass | Fail | Notes |
|---|---:|---:|---|
| Camera starts after user action / permission grant | `__` | `__` |  |
| Hand skeleton appears over the live video | `__` | `__` |  |
| Video stays local; only landmarks are sent to backend | `__` | `__` | Confirm in Network tab payloads / WS messages |
| Letters confirm only after the configured hold duration | `__` | `__` | No instant letter insertion |
| Same letter can be confirmed repeatedly when signed again | `__` | `__` | Example: `LL` in `HELLO` |
| DETR UI is not active or offered in Spelling Mode | `__` | `__` |  |
| No `/api/recognition/detr/frame` requests appear in Network tab | `__` | `__` |  |

## 2. Rule Gesture Mode

Expected: default Gesture Mode uses rule/landmark logic, not DETR frame
inference.

| Check | Pass | Fail | Notes |
|---|---:|---:|---|
| Gesture Mode switches on/off correctly | `__` | `__` |  |
| Rule Gesture Engine badge appears when DETR is not enabled | `__` | `__` |  |
| No `/api/recognition/detr/frame` requests appear | `__` | `__` |  |
| Gesture predictions require hold confirmation | `__` | `__` | No instant firing |
| Gesture cooldown prevents duplicate spam | `__` | `__` | Hold same gesture after confirm |
| Wrong gesture can be undone from sentence UI | `__` | `__` |  |
| Random hand movement does not spam sentence tokens | `__` | `__` |  |

## 3. Enhanced Gesture Engine Disabled

Expected: with backend DETR flags off, the frontend cannot enable DETR
and frame inference stays impossible.

Backend setup:

```text
ENABLE_DETR_GESTURE_ENGINE=false
ENABLE_FRAME_INFERENCE=false
```

| Check | Pass | Fail | Notes |
|---|---:|---:|---|
| `/api/recognition/capabilities` reports DETR unavailable | `__` | `__` |  |
| Frontend shows Enhanced Gesture Engine unavailable state | `__` | `__` |  |
| No enable button is shown while unavailable | `__` | `__` |  |
| UI explains why DETR is disabled/unavailable | `__` | `__` | Exact backend reason is acceptable |
| `/api/recognition/detr/frame` returns `503` | `__` | `__` | Should not decode frame body while disabled |
| No frame inference requests start from the browser | `__` | `__` |  |

## 4. Enhanced Gesture Engine Enabled

Current production demos should leave DETR disabled. Run this section
only for a local/demo-only experiment after the product owner explicitly
chooses to show the guarded DETR path as experimental. Proxy negatives do
not prove real-world safety.

Backend setup:

```text
ENABLE_DETR_GESTURE_ENGINE=true
ENABLE_FRAME_INFERENCE=true
DETR_MODEL_BUNDLE_PATH=<evaluated bundle .pt>
DETR_EVALUATION_REPORT_PATH=<matching report.json>
DETR_SHIPPABLE_CLASSES=thank_you
```

Expected: DETR starts only after explicit user consent, and any exposed
gesture is labeled/treated as experimental. Current local/demo candidate:
`thank_you` only. Safe exposed production gestures: none.

| Check | Pass | Fail | Notes |
|---|---:|---:|---|
| `/api/recognition/capabilities` reports DETR available | `__` | `__` |  |
| `/api/recognition/detr/evaluation` returns model/evaluation summary | `__` | `__` |  |
| User sees frame-inference privacy notice before enable | `__` | `__` |  |
| User must explicitly click enable | `__` | `__` | No default-on behavior |
| `/api/recognition/detr/frame` requests start only after enable | `__` | `__` | Watch Network tab |
| Bounding-box overlay appears for DETR detections | `__` | `__` |  |
| Only the guarded experimental gesture appears in UI/sentence path | `__` | `__` | Current local/demo candidate: `THANK YOU`; safe production set is empty |
| Experimental gestures remain hidden | `__` | `__` | Example: `STOP`, `GOOD`, `OKAY` unless evaluation marks safe |
| Model confidence label appears | `__` | `__` | Should reflect evaluation threshold |
| Disabling DETR stops frame requests | `__` | `__` |  |
| Switching to Spelling Mode stops frame requests | `__` | `__` |  |
| Switching to Demo Mode stops frame requests | `__` | `__` |  |

## 5. Demo Mode

Expected: Demo Mode is simulated input, visibly labeled, and isolated
from live recognition.

| Check | Pass | Fail | Notes |
|---|---:|---:|---|
| Switching to Demo Mode releases camera | `__` | `__` | Browser camera indicator should turn off |
| Simulated-input label is visible | `__` | `__` |  |
| No live WebSocket recognition requests continue | `__` | `__` |  |
| No DETR frame inference requests occur | `__` | `__` |  |
| Demo playback uses scripted input | `__` | `__` | Clearly not presented as live recognition |
| AI polish call is real | `__` | `__` | Uses selected provider; failure shown honestly |
| Save transcript is simulated only | `__` | `__` | Demo sessions must not write to DB |

## 6. Privacy

Expected: product behavior matches privacy copy.

| Check | Pass | Fail | Notes |
|---|---:|---:|---|
| Privacy page says Spelling/default Gesture use landmarks only | `__` | `__` |  |
| Privacy page explains optional DETR frame inference separately | `__` | `__` |  |
| Raw frames are not logged by backend | `__` | `__` | Check backend logs during DETR request |
| Raw frames are not saved to disk or database | `__` | `__` | Check data/uploads/temp dirs if any |
| Session saves contain text/metadata only | `__` | `__` |  |
| User cloud AI keys are not stored server-side | `__` | `__` |  |
| Ollama local mode calls `localhost:11434` from browser | `__` | `__` | Backend should not proxy user-local Ollama |

## 7. Sessions

Expected: session persistence is authenticated and does not save demo
data.

| Check | Pass | Fail | Notes |
|---|---:|---:|---|
| Signed-out save button/state is hidden or disabled | `__` | `__` |  |
| Signed-in save succeeds for non-empty real session | `__` | `__` |  |
| Saved session includes raw ASL-order text | `__` | `__` |  |
| Saved session includes polished English when present | `__` | `__` |  |
| History drawer/list loads previous sessions | `__` | `__` |  |
| Session details open correctly | `__` | `__` |  |
| Delete session works if enabled | `__` | `__` |  |
| Another user cannot access the saved session | `__` | `__` | Verify auth ownership |
| Demo sessions do not save to database | `__` | `__` |  |

## 8. AI Polish

Expected: provider routing is explicit, errors are clear, and output
does not invent details.

| Check | Pass | Fail | Notes |
|---|---:|---:|---|
| Groq default works, or shows clear missing-key/error state | `__` | `__` |  |
| User Groq key routes correctly | `__` | `__` |  |
| Gemini key routes correctly | `__` | `__` |  |
| Anthropic key routes correctly | `__` | `__` |  |
| Ollama local path calls browser `localhost:11434` | `__` | `__` |  |
| Timeout/error falls back gracefully | `__` | `__` |  |
| Output preserves meaning and does not add facts | `__` | `__` | Try ASL-order examples |

Suggested polish inputs:

```text
YESTERDAY I GO STORE BUY FOOD
I NOT UNDERSTAND
TOMORROW MEETING YOU COME?
STORE WHERE?
ME NAME DANIYAL
THANK YOU HELP ME
```

## 9. Failure Cases

Expected: failures are visible and recoverable, not silent.

| Case | Expected Result | Pass | Fail | Notes |
|---|---|---:|---:|---|
| Backend off | UI shows connection/backend error | `__` | `__` |  |
| WebSocket disconnected | Live recognition shows disconnected/retry state | `__` | `__` |  |
| DETR model missing | Capabilities/evaluation reports unavailable | `__` | `__` |  |
| DETR evaluation report missing | DETR unavailable; clear reason | `__` | `__` |  |
| Frame inference disabled | `/api/recognition/detr/frame` returns `503` | `__` | `__` |  |
| Invalid image frame | DETR frame endpoint returns `422` | `__` | `__` |  |
| Oversized image frame | DETR frame endpoint returns `413` or `422` | `__` | `__` |  |
| AI provider timeout | Clear error, original text remains usable | `__` | `__` |  |
| Database unavailable | Session routes show useful 503/error state | `__` | `__` |  |
| Clerk unavailable/misconfigured | Save/history unavailable without crashing app | `__` | `__` |  |

## 10. Final Demo Path

Recommended order for interviews, investor-style demos, or portfolio
reviews.

| Step | Pass | Fail | Notes |
|---|---:|---:|---|
| Start with Demo Mode | `__` | `__` | Explain simulated input clearly |
| Play a reliable scripted phrase | `__` | `__` | Example: `YESTERDAY I GO STORE BUY FOOD` |
| Run AI polish and show before/after | `__` | `__` |  |
| Switch to Live Spelling Mode | `__` | `__` | Show real camera + landmarks |
| Spell a short word | `__` | `__` | Keep it simple: `HI`, `ME`, or name initials |
| Show default Rule Gesture Mode | `__` | `__` | Only if lighting/camera are cooperating |
| Explain DETR Enhanced Engine status | `__` | `__` | Implemented but disabled pending real-world negatives |
| Close with limitations and roadmap | `__` | `__` | No full-ASL claim |

## Known Limitations

- HANDFLOW is not a certified interpreter or medical/emergency
  communication device.
- The current product focuses on fingerspelling, a small reliable gesture
  set, and AI-assisted English reconstruction. It does not implement full
  continuous ASL translation.
- Letter recognition can still confuse similar handshapes under poor
  lighting, bad camera angles, or partial hand visibility.
- Default Gesture Mode intentionally recognizes a small set to reduce
  false positives.
- DETR Enhanced Gesture Engine must remain gated by evaluation. A narrow
  positive-set result and proxy negatives are not enough; real webcam
  negatives or a credible external negative dataset must pass before
  production rollout.
- `thank_you` is only a local/demo experimental DETR candidate. Safe
  exposed production DETR gestures are currently none.
- AI polish is probabilistic. It should preserve meaning, but users need
  visible before/after text and the ability to keep the original.
- Production WebSocket origin enforcement is a known limitation if not
  separately configured.

## Sign-Off

Tester initials: `____`

Date completed: `YYYY-MM-DD`

Release / demo approved: `yes / no`

Blocking issues:

```text
1.
2.
3.
```
