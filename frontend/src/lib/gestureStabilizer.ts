import type { GestureStabilizerConfig } from "./recognitionConstants";

type WindowEntry = {
  label: string;
  confidence: number;
  timestamp: number;
};

export type GestureSnapshot = {
  /** Gesture currently accumulating hold time; shown to the user before confirmation. */
  candidateGesture: string;
  /** Set only on the update() call where a gesture crosses the confirmation threshold. */
  confirmedGesture: string | null;
  /** 0..1 progress toward confirming the current candidate. */
  holdProgress: number;
  /** Confidence of the most recent raw prediction. */
  confidence: number;
  /** Whether the current candidate specifically is still blocked by its own cooldown. */
  isCoolingDown: boolean;
};

const EMPTY_SNAPSHOT: Omit<GestureSnapshot, "confidence"> = {
  candidateGesture: "",
  confirmedGesture: null,
  holdProgress: 0,
  isCoolingDown: false,
};

/**
 * Temporal smoother for whole-word gesture predictions.
 *
 * Mirrors LetterStabilizer's hold/cooldown contract with a longer hold window
 * and a per-gesture cooldown after each successful confirmation. This prevents
 * accidental repeat firing of the same gesture while allowing a different
 * gesture to confirm immediately after.
 *
 * This module never runs during Spelling Mode; callers feed it only Gesture
 * Mode WebSocket predictions with type `"word"`.
 *
 * @param rawLabel - Current frame's gesture word prediction.
 * @param confidence - Gesture rule confidence from 0 to 1.
 * @param timestampMs - Monotonic-ish timestamp used for hold/cooldown timing.
 * @returns Snapshot with `confirmedGesture | null`, hold progress, and cooldown state.
 */
export class GestureStabilizer {
  private window: WindowEntry[] = [];
  private streakLabel = "";
  private streakStartMs = 0;
  private cooldownUntilByLabel = new Map<string, number>();

  constructor(private config: GestureStabilizerConfig) {}

  updateConfig(config: GestureStabilizerConfig): void {
    this.config = config;
  }

  reset(): void {
    this.window = [];
    this.streakLabel = "";
    this.streakStartMs = 0;
    this.cooldownUntilByLabel.clear();
  }

  update(rawLabel: string, confidence: number, timestampMs: number): GestureSnapshot {
    const label = rawLabel ? rawLabel.toUpperCase() : "";
    const meetsConfidence = Boolean(label) && confidence >= this.config.minConfidence;

    this.pushWindowEntry({ label, confidence, timestamp: timestampMs });

    if (!meetsConfidence) {
      this.streakLabel = "";
      this.streakStartMs = 0;
      return { ...EMPTY_SNAPSHOT, confidence };
    }

    if (label !== this.streakLabel) {
      this.streakLabel = label;
      this.streakStartMs = timestampMs;
    }

    const holdDurationMs = timestampMs - this.streakStartMs;
    const holdProgress = Math.min(holdDurationMs / this.config.minHoldMs, 1);
    const cooldownUntil = this.cooldownUntilByLabel.get(label) ?? 0;
    const isCoolingDown = timestampMs < cooldownUntil;
    const canConfirm = holdDurationMs >= this.config.minHoldMs && !isCoolingDown;

    if (!canConfirm) {
      return {
        candidateGesture: label,
        confirmedGesture: null,
        holdProgress,
        confidence,
        isCoolingDown,
      };
    }

    // Confirm, then restart the hold clock and set this label's own
    // cooldown so a continuously-held gesture needs a fresh hold + cooldown
    // before firing again — other gestures are unaffected.
    this.streakStartMs = timestampMs;
    this.cooldownUntilByLabel.set(label, timestampMs + this.config.cooldownMs);

    return {
      candidateGesture: label,
      confirmedGesture: label,
      holdProgress: 1,
      confidence,
      isCoolingDown: true,
    };
  }

  private pushWindowEntry(entry: WindowEntry): void {
    this.window.push(entry);
    if (this.window.length > this.config.windowSize) {
      this.window.shift();
    }
  }
}
