/**
 * Policy for the optional DETR Enhanced Gesture Engine.
 *
 * Every product rule lives here as pure logic so it is testable without
 * a DOM: where the option may appear (Gesture Mode + Live Mode ONLY),
 * the consent-before-enable state machine (the privacy notice is not
 * skippable), the active-engine badge, DETR->product label mapping, and
 * bbox overlay math.
 *
 * Fusion contract: DETR detections are converted by toGesturePrediction()
 * into the SAME {label, confidence} prediction shape the WebSocket
 * gesture pipeline produces, and TranslateExperience feeds that into
 * useWordBuilder as a type:"word" prediction -- which routes it through
 * GestureStabilizer's hold/cooldown smoothing exactly like rule-based
 * gestures. Nothing in this module (or the DETR path anywhere) imports
 * or calls sentenceBuilder directly; confirmed words only ever reach the
 * sentence through the stabilizer -> word-builder flow.
 */

export type RecognitionModeLike = "spelling" | "gesture";
export type AppModeLike = "live" | "demo";

export type DetrDetection = {
  label: string;
  type: "gesture";
  confidence: number;
  /** normalized [cx, cy, w, h] relative to the original frame */
  bbox: [number, number, number, number];
  engine: "detr";
  inference_ms: number;
};

export type DetrCapability = {
  engine: string;
  available: boolean;
  reason: string | null;
  evaluation?: DetrEvaluationSummary | null;
};

export type DetrEvaluationSummary = {
  model_version: string | null;
  trained_classes: string[];
  shippable_classes: string[];
  recommended_threshold: number | null;
  evaluation_date: string | null;
  negative_false_positive_rate: number | null;
  limitations: string[];
};

// ── user-facing strings (spec'd verbatim) ────────────────────────────────

export const DETR_OPTION_LABEL = "Enhanced Gesture Engine";
export const DETR_ENABLE_BUTTON_LABEL = "Enable Enhanced Gesture Engine";
export const DETR_PRIVACY_NOTICE =
  "This mode processes camera frames for gesture detection. " +
  "Standard Spelling Mode sends only hand landmarks.";
export const MODEL_CONFIDENCE_LABEL = "model confidence";

// ── visibility + lifecycle rules ─────────────────────────────────────────

/** The DETR option exists ONLY inside Gesture Mode, and never in Demo
 * Mode. Spelling Mode must never even show it. */
export function isDetrOptionVisible(
  recognitionMode: RecognitionModeLike,
  appMode: AppModeLike,
): boolean {
  return recognitionMode === "gesture" && appMode === "live";
}

/** Leaving Gesture Mode or entering Demo Mode tears the DETR path down. */
export function shouldDeactivateDetr(
  recognitionMode: RecognitionModeLike,
  appMode: AppModeLike,
): boolean {
  return !isDetrOptionVisible(recognitionMode, appMode);
}

// ── active engine badge ──────────────────────────────────────────────────

export type EngineBadgeLabel =
  | "Landmark Engine"
  | "Rule Gesture Engine"
  | "DETR Enhanced Engine";

export function activeEngineBadge(
  recognitionMode: RecognitionModeLike,
  detrActive: boolean,
): EngineBadgeLabel {
  if (recognitionMode === "spelling") {
    return "Landmark Engine";
  }
  return detrActive ? "DETR Enhanced Engine" : "Rule Gesture Engine";
}

// ── consent state machine (DETR is never default; consent is mandatory) ──

export type DetrUiState =
  | { phase: "checking" }
  | { phase: "unavailable"; reason: string }
  | { phase: "available" }
  | { phase: "consent" }
  | { phase: "enabled" };

export type DetrUiEvent =
  | { type: "capability"; capability: DetrCapability }
  | { type: "request-enable" }
  | { type: "confirm-enable" }
  | { type: "cancel-consent" }
  | { type: "disable" }
  | {
      type: "context-changed";
      recognitionMode: RecognitionModeLike;
      appMode: AppModeLike;
    };

export function detrReducer(state: DetrUiState, event: DetrUiEvent): DetrUiState {
  switch (event.type) {
    case "capability":
      // A capability update never silently enables anything: an enabled
      // engine that becomes unavailable shuts off; an available report
      // only ever lands in the DISABLED "available" state.
      if (!event.capability.available) {
        return {
          phase: "unavailable",
          reason: event.capability.reason ?? "DETR unavailable",
        };
      }
      return state.phase === "enabled" ? state : { phase: "available" };
    case "request-enable":
      // The privacy notice is not skippable: the only path to "enabled"
      // is available -> consent -> confirm-enable.
      return state.phase === "available" ? { phase: "consent" } : state;
    case "confirm-enable":
      return state.phase === "consent" ? { phase: "enabled" } : state;
    case "cancel-consent":
      return state.phase === "consent" ? { phase: "available" } : state;
    case "disable":
      return state.phase === "enabled" ? { phase: "available" } : state;
    case "context-changed":
      // Switching to Spelling Mode disables the DETR path; switching to
      // Demo Mode tears down live inference. A pending consent prompt is
      // also dismissed -- it must never linger into a mode where the
      // option itself is hidden.
      if (
        shouldDeactivateDetr(event.recognitionMode, event.appMode) &&
        (state.phase === "enabled" || state.phase === "consent")
      ) {
        return { phase: "available" };
      }
      return state;
    default:
      return state;
  }
}

// ── DETR label -> product gesture word mapping (fusion input) ────────────

/** Maps the DETR model's snake_case classes onto the exact word labels
 * the existing rule-gesture pipeline emits, so the stabilizer and word
 * builder cannot tell the engines apart. THANK YOU has no rule-based
 * equivalent (it needs motion) -- it is net-new DETR capability. */
export const DETR_LABEL_TO_GESTURE_WORD: Record<string, string> = {
  hello: "HELLO",
  thank_you: "THANK YOU",
  i_love_you: "I LOVE YOU",
  stop: "STOP",
  good: "GOOD",
  okay: "OKAY",
};

export function mapDetrLabel(label: string): string | null {
  return DETR_LABEL_TO_GESTURE_WORD[label] ?? null;
}

/** Gestures that passed the per-class positive-test gates in the
 * 2026-07-08 evaluation run at confidence 0.60 -- see
 * runs/eval_20260708_230435/report.json and the README results block.
 * Production readiness still FAILS because the negative split is missing;
 * stop/good/okay have zero labeled data and are EXPERIMENTAL. The model's
 * 6-class head can still emit unmeasured labels, so anything outside this
 * list is dropped before it can reach the overlay or the word pipeline.
 * Re-run evaluation_report.py and update this list only when new data passes. */
export const DETR_SHIPPED_GESTURE_WORDS: readonly string[] = [
  "HELLO",
  "THANK YOU",
  "I LOVE YOU",
];

export function isShippedGestureWord(word: string): boolean {
  return DETR_SHIPPED_GESTURE_WORDS.includes(word);
}

export function evaluatedGestureWords(capability?: DetrCapability | null): string[] {
  const classes = capability?.evaluation?.shippable_classes;
  if (!classes?.length) {
    return [...DETR_SHIPPED_GESTURE_WORDS];
  }
  const words = classes
    .map((label) => mapDetrLabel(label))
    .filter((word): word is string => Boolean(word))
    .filter(isShippedGestureWord);
  return [...new Set(words)];
}

export function recommendedConfidenceLabel(capability?: DetrCapability | null): string {
  const threshold = capability?.evaluation?.recommended_threshold;
  if (typeof threshold !== "number" || Number.isNaN(threshold) || threshold <= 0) {
    return "evaluation threshold";
  }
  return `≥ ${Math.round(threshold * 100)}%`;
}

/** Keeps only detections whose mapped word passed evaluation. Applied to
 * every DETR response before it touches state, so experimental classes
 * are invisible in the product (no overlay box, no word candidate). */
export function filterShippedDetections(detections: DetrDetection[]): DetrDetection[] {
  return detections.filter((detection) => {
    const mapped = mapDetrLabel(detection.label);
    return mapped !== null && isShippedGestureWord(mapped);
  });
}

/** Highest-confidence SHIPPED detection, as a pipeline-shaped prediction --
 * or null when nothing shippable was detected (the caller feeds an empty
 * prediction so the stabilizer resets, same as a hand leaving the frame).
 * Unknown and experimental labels are both dropped defensively. */
export function toGesturePrediction(
  detections: DetrDetection[],
): { label: string; confidence: number } | null {
  let best: { label: string; confidence: number } | null = null;
  for (const detection of detections) {
    const mapped = mapDetrLabel(detection.label);
    if (!mapped || !isShippedGestureWord(mapped)) {
      continue;
    }
    if (!best || detection.confidence > best.confidence) {
      best = { label: mapped, confidence: detection.confidence };
    }
  }
  return best;
}

// ── bbox overlay math ────────────────────────────────────────────────────

export type OverlayRect = {
  x: number;
  y: number;
  width: number;
  height: number;
  label: string;
  confidence: number;
};

/** Normalized cxcywh boxes -> pixel rects for a canvas of the given size,
 * clamped to the canvas. `mirrored` flips horizontally for a mirrored
 * preview (the current canvas draws unmirrored video, so callers pass
 * false today -- the flip is here so a future mirror can't silently
 * misalign the overlay). */
export function computeBboxRects(
  detections: DetrDetection[],
  canvasWidth: number,
  canvasHeight: number,
  mirrored = false,
): OverlayRect[] {
  return detections.map((detection) => {
    const [cx, cy, w, h] = detection.bbox;
    const centerX = mirrored ? 1 - cx : cx;
    let x = (centerX - w / 2) * canvasWidth;
    let y = (cy - h / 2) * canvasHeight;
    let width = w * canvasWidth;
    let height = h * canvasHeight;
    if (x < 0) {
      width += x;
      x = 0;
    }
    if (y < 0) {
      height += y;
      y = 0;
    }
    width = Math.max(0, Math.min(width, canvasWidth - x));
    height = Math.max(0, Math.min(height, canvasHeight - y));
    return {
      x,
      y,
      width,
      height,
      label: mapDetrLabel(detection.label) ?? detection.label,
      confidence: detection.confidence,
    };
  });
}
