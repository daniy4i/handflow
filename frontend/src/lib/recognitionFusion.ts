/**
 * RecognitionFusion -- the single normalized decision layer every
 * recognition engine's predictions pass through before anything reaches
 * the word/sentence flow.
 *
 * Inputs it normalizes:
 *   - landmark letter classifier  (engine: "landmark",     type: "letter")
 *   - rule gesture recognizer     (engine: "rule_gesture", type: "gesture")
 *   - DETR gesture detector       (engine: "detr",         type: "gesture")
 *   - Demo Mode scripted input    (engine: "demo" -- ALWAYS rejected here;
 *     Demo Mode is isolated and simulated and renders through its own
 *     panel, never through live recognition)
 *
 * Every prediction runs the same gauntlet, in order: staleness check,
 * demo isolation, DETR gating (Gesture Mode only + user-enabled +
 * backend frame inference on), no-hand handling, mode/type validation,
 * confidence threshold, gesture neutral-reset enforcement, and finally
 * the temporal stabilizers (hold duration + cooldown). The stabilizers
 * themselves (LetterStabilizer / GestureStabilizer) are owned by this
 * class -- no caller feeds them directly anymore.
 *
 * NO engine writes to sentenceBuilder. This module never imports it;
 * it only emits FusionResults, and the word-builder hook consumes
 * status === "confirmed" events to drive sentence construction.
 */
import { LetterStabilizer } from "./letterStabilizer";
import { GestureStabilizer } from "./gestureStabilizer";
import type {
  GestureStabilizerConfig,
  LetterStabilizerConfig,
} from "./recognitionConstants";

export type FusionEngine = "landmark" | "rule_gesture" | "detr" | "demo";
export type FusionType = "letter" | "gesture";

export type FusionStatus =
  | "idle"
  | "no_hand"
  | "candidate"
  | "holding"
  | "confirmed"
  | "rejected"
  | "cooldown"
  | "reset_required";

export type FusionRejectionReason =
  | "wrong_mode"
  | "low_confidence"
  | "unstable"
  | "cooldown"
  | "duplicate_hold"
  | "no_hand"
  | "engine_disabled"
  | "frame_inference_disabled"
  | "stale_prediction";

export type FusionInput = {
  engine: FusionEngine;
  type: FusionType;
  /** Empty string means "no hand / no prediction this frame". */
  label: string;
  confidence: number;
  frameId: number;
  timestampMs: number;
  /** Normalized cxcywh; only DETR provides one. */
  bbox?: [number, number, number, number] | null;
};

export type FusionContext = {
  recognitionMode: "spelling" | "gesture";
  appMode: "live" | "demo";
  detrEnabled: boolean;
  frameInferenceEnabled: boolean;
};

export type FusionResult = {
  status: FusionStatus;
  label: string;
  type: FusionType;
  engine: FusionEngine;
  confidence: number;
  bbox: [number, number, number, number] | null;
  reason: FusionRejectionReason | null;
  /** Epoch ms of the confirming update; null for every other status. */
  confirmedAt: number | null;
  /** Additive UI hint (not part of the minimal contract): 0..1 progress
   * toward confirmation for candidate/holding, 1 on confirmed. */
  holdProgress: number;
};

export const IDLE_RESULT: FusionResult = {
  status: "idle",
  label: "",
  type: "letter",
  engine: "landmark",
  confidence: 0,
  bbox: null,
  reason: null,
  confirmedAt: null,
  holdProgress: 0,
};

/** An older frameId within this window of the newest one is an
 * out-of-order duplicate (stale). A jump LARGER than this is a source
 * switch (WebSocket ids vs the DETR loop's high range) and re-bases. */
const STALE_FRAME_WINDOW = 10_000;

type FusionConfigs = {
  letter: LetterStabilizerConfig;
  gesture: GestureStabilizerConfig;
};

export class RecognitionFusion {
  private letterStabilizer: LetterStabilizer;
  private gestureStabilizer: GestureStabilizer;
  private letterConfig: LetterStabilizerConfig;
  private gestureConfig: GestureStabilizerConfig;
  private lastFrameId = 0;
  private lastResult: FusionResult = IDLE_RESULT;
  // Neutral-reset bookkeeping for repeated gestures: after a confirm, the
  // same gesture may not confirm again -- even once its cooldown expires --
  // until the stream has left it (a different label or a no-hand frame).
  // Letters intentionally do NOT get this rule: repeating a letter after
  // its cooldown is how double letters ("LL", "OO") are spelled.
  private lastConfirmedGesture = "";
  private gestureNeutralSeen = true;
  private gestureCooldownUntilMs = 0;

  constructor(configs: FusionConfigs) {
    this.letterConfig = configs.letter;
    this.gestureConfig = configs.gesture;
    this.letterStabilizer = new LetterStabilizer(configs.letter);
    this.gestureStabilizer = new GestureStabilizer(configs.gesture);
  }

  setLetterConfig(config: LetterStabilizerConfig): void {
    this.letterConfig = config;
    this.letterStabilizer.updateConfig(config);
  }

  getLastResult(): FusionResult {
    return this.lastResult;
  }

  resetLetterHold(): void {
    this.letterStabilizer.reset();
  }

  resetAll(): void {
    this.letterStabilizer.reset();
    this.gestureStabilizer.reset();
    this.lastConfirmedGesture = "";
    this.gestureNeutralSeen = true;
    this.gestureCooldownUntilMs = 0;
    this.lastResult = IDLE_RESULT;
  }

  process(input: FusionInput, context: FusionContext): FusionResult {
    const result = this.evaluate(input, context);
    this.lastResult = result;
    return result;
  }

  private evaluate(input: FusionInput, context: FusionContext): FusionResult {
    const base: FusionResult = {
      status: "rejected",
      label: input.label,
      type: input.type,
      engine: input.engine,
      confidence: input.confidence,
      bbox: input.bbox ?? null,
      reason: null,
      confirmedAt: null,
      holdProgress: 0,
    };

    // 1. Staleness -- a repeated or recently-out-of-order frame must not
    // touch any state. Huge backward jumps are source switches (the DETR
    // loop's id range vs WebSocket ids) and re-base instead.
    const delta = this.lastFrameId - input.frameId;
    if (input.frameId === this.lastFrameId || (delta > 0 && delta <= STALE_FRAME_WINDOW)) {
      return { ...base, reason: "stale_prediction" };
    }
    this.lastFrameId = input.frameId;

    // 2. Demo Mode is isolated and simulated: live engines never run in
    // it, and scripted demo input never enters live recognition.
    if (context.appMode === "demo" || input.engine === "demo") {
      return { ...base, reason: "wrong_mode" };
    }

    // 3. DETR gates: user opt-in, backend frame inference, Gesture Mode only.
    if (input.engine === "detr") {
      if (!context.detrEnabled) {
        return { ...base, reason: "engine_disabled" };
      }
      if (!context.frameInferenceEnabled) {
        return { ...base, reason: "frame_inference_disabled" };
      }
      if (context.recognitionMode !== "gesture") {
        return { ...base, reason: "wrong_mode" };
      }
    }

    // 4. No hand / no prediction this frame: reset every hold so a brief
    // disappearance can never stitch two separate appearances into one
    // continuous hold, and clear the gesture neutral-reset requirement.
    if (!input.label) {
      this.letterStabilizer.reset();
      this.gestureStabilizer.reset();
      this.gestureNeutralSeen = true;
      return { ...base, status: "no_hand", reason: "no_hand" };
    }

    // 5. Mode validation: Spelling Mode accepts only letters, Gesture
    // Mode accepts only gestures. The stabilizer for the wrong-mode type
    // resets so nothing accumulates across a mode mismatch.
    if (context.recognitionMode === "spelling" && input.type !== "letter") {
      this.gestureStabilizer.reset();
      return { ...base, reason: "wrong_mode" };
    }
    if (context.recognitionMode === "gesture" && input.type !== "gesture") {
      this.letterStabilizer.reset();
      return { ...base, reason: "wrong_mode" };
    }

    // 6. Confidence threshold (per-type). Same-label dips do not reset
    // the running hold -- the frame simply doesn't count toward it.
    const config = input.type === "letter" ? this.letterConfig : this.gestureConfig;
    if (input.confidence < config.minConfidence) {
      return { ...base, reason: "low_confidence" };
    }

    // 7. Neutral reset for repeated gestures (gestures only -- see the
    // field comment). During the cooldown window the stabilizer reports
    // "cooldown" below; once the window has passed, a continuous re-hold
    // of the same gesture demands an explicit neutral first.
    if (input.type === "gesture") {
      if (input.label !== this.lastConfirmedGesture) {
        this.gestureNeutralSeen = true;
      } else if (
        !this.gestureNeutralSeen &&
        input.timestampMs >= this.gestureCooldownUntilMs
      ) {
        return { ...base, status: "reset_required", reason: "duplicate_hold" };
      }
    }

    // 8. Temporal stabilizer: hold duration + cooldown.
    if (input.type === "gesture") {
      const snapshot = this.gestureStabilizer.update(
        input.label,
        input.confidence,
        input.timestampMs,
      );
      if (snapshot.confirmedGesture) {
        this.lastConfirmedGesture = snapshot.confirmedGesture;
        this.gestureNeutralSeen = false;
        this.gestureCooldownUntilMs = input.timestampMs + this.gestureConfig.cooldownMs;
        return {
          ...base,
          status: "confirmed",
          label: snapshot.confirmedGesture,
          confirmedAt: input.timestampMs,
          holdProgress: 1,
        };
      }
      if (snapshot.isCoolingDown) {
        return { ...base, status: "cooldown", reason: "cooldown" };
      }
      if (!snapshot.candidateGesture) {
        return { ...base, reason: "unstable" };
      }
      return this.flagBrokenHold(
        {
          ...base,
          status: snapshot.holdProgress === 0 ? "candidate" : "holding",
          label: snapshot.candidateGesture,
          holdProgress: snapshot.holdProgress,
        },
        base,
      );
    }

    const snapshot = this.letterStabilizer.update(
      input.label,
      input.confidence,
      input.timestampMs,
    );
    if (snapshot.confirmedLetter) {
      return {
        ...base,
        status: "confirmed",
        label: snapshot.confirmedLetter,
        confirmedAt: input.timestampMs,
        holdProgress: 1,
      };
    }
    if (snapshot.isCoolingDown) {
      return { ...base, status: "cooldown", reason: "cooldown" };
    }
    if (!snapshot.candidateLetter) {
      return { ...base, reason: "unstable" };
    }
    return this.flagBrokenHold(
      {
        ...base,
        status: snapshot.holdProgress === 0 ? "candidate" : "holding",
        label: snapshot.candidateLetter,
        holdProgress: snapshot.holdProgress,
      },
      base,
    );
  }

  /** A label change that interrupts an in-progress hold is reported as
   * one "rejected: unstable" result for the broken hold before the new
   * label starts showing as a candidate on the next update. The
   * stabilizer has already restarted its streak internally, so nothing
   * is lost -- this only surfaces the interruption explicitly. */
  private flagBrokenHold(next: FusionResult, base: FusionResult): FusionResult {
    const previous = this.lastResult;
    if (
      next.status === "candidate" &&
      previous.status === "holding" &&
      previous.type === next.type &&
      previous.label !== next.label
    ) {
      return { ...base, reason: "unstable" };
    }
    return next;
  }
}

/** Adapts the pipeline's raw prediction surface (WebSocket or DETR) into
 * a FusionInput. predictionType "word" is a gesture; the ensemble hint
 * "letter_in_gesture_mode" stays a letter so mode validation rejects it
 * with wrong_mode (matching its established never-builds-words semantics);
 * "none" forces the no-hand path regardless of any leftover label. */
export function toFusionInput(args: {
  engine: FusionEngine;
  prediction: string;
  confidence: number;
  frameId: number;
  predictionType: "letter" | "word" | "none" | "letter_in_gesture_mode";
  timestampMs: number;
  bbox?: [number, number, number, number] | null;
}): FusionInput {
  return {
    engine: args.engine,
    type: args.predictionType === "word" ? "gesture" : "letter",
    label: args.predictionType === "none" ? "" : args.prediction,
    confidence: args.confidence,
    frameId: args.frameId,
    timestampMs: args.timestampMs,
    bbox: args.bbox ?? null,
  };
}
