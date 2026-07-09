import type { LetterStabilizerConfig } from "./recognitionConstants";

type WindowEntry = {
  label: string;
  confidence: number;
  timestamp: number;
};

export type StabilizerSnapshot = {
  /** Letter currently accumulating hold time; shown to the user before confirmation. */
  candidateLetter: string;
  /** Set only on the update() call where a letter crosses the confirmation threshold. */
  confirmedLetter: string | null;
  /** 0..1 progress toward confirming the current candidate. */
  holdProgress: number;
  /** Confidence of the most recent raw prediction. */
  confidence: number;
  /** Whether a just-confirmed letter is still blocking re-confirmation. */
  isCoolingDown: boolean;
};

const EMPTY_SNAPSHOT: Omit<StabilizerSnapshot, "confidence"> = {
  candidateLetter: "",
  confirmedLetter: null,
  holdProgress: 0,
  isCoolingDown: false,
};

/**
 * Temporal smoother for frame-level letter predictions.
 *
 * Requires the same letter to remain stable for `minHoldMs` above
 * `minConfidence` before committing it to the word builder. A momentary
 * confidence dip on the same letter does not reset the hold, but a different
 * label does. This prevents flickering predictions from generating false
 * letters while preserving normal signing speed.
 *
 * @param rawLabel - Current frame's letter prediction.
 * @param confidence - Classifier confidence from 0 to 1.
 * @param timestampMs - Monotonic-ish timestamp used for hold/cooldown timing.
 * @returns Snapshot with `confirmedLetter | null` and `holdProgress` from 0 to 1.
 */
export class LetterStabilizer {
  private window: WindowEntry[] = [];
  private streakLabel = "";
  private streakStartMs = 0;
  private cooldownUntilMs = 0;

  constructor(private config: LetterStabilizerConfig) {}

  updateConfig(config: LetterStabilizerConfig): void {
    this.config = config;
  }

  reset(): void {
    this.window = [];
    this.streakLabel = "";
    this.streakStartMs = 0;
    this.cooldownUntilMs = 0;
  }

  update(rawLabel: string, confidence: number, timestampMs: number): StabilizerSnapshot {
    const label = rawLabel ? rawLabel.toUpperCase() : "";
    const meetsConfidence = Boolean(label) && confidence >= this.config.minConfidence;

    this.pushWindowEntry({ label, confidence, timestamp: timestampMs });

    if (!meetsConfidence) {
      if (label && label === this.streakLabel) {
        const holdDurationMs = timestampMs - this.streakStartMs;
        return {
          candidateLetter: label,
          confirmedLetter: null,
          holdProgress: Math.min(holdDurationMs / this.config.minHoldMs, 1),
          confidence,
          isCoolingDown: timestampMs < this.cooldownUntilMs,
        };
      }

      this.streakLabel = "";
      this.streakStartMs = 0;
      return {
        ...EMPTY_SNAPSHOT,
        confidence,
        isCoolingDown: timestampMs < this.cooldownUntilMs,
      };
    }

    if (label !== this.streakLabel) {
      this.streakLabel = label;
      this.streakStartMs = timestampMs;
    }

    const holdDurationMs = timestampMs - this.streakStartMs;
    const holdProgress = Math.min(holdDurationMs / this.config.minHoldMs, 1);
    const isCoolingDown = timestampMs < this.cooldownUntilMs;
    const canConfirm = holdDurationMs >= this.config.minHoldMs && !isCoolingDown;

    if (!canConfirm) {
      return {
        candidateLetter: label,
        confirmedLetter: null,
        holdProgress,
        confidence,
        isCoolingDown,
      };
    }

    // Confirm, then restart both the hold clock and the cooldown so a
    // continuously-held letter needs a fresh hold + cooldown window before
    // it can fire again (double letters require the user to keep holding
    // past the cooldown, not just release and re-form the handshape).
    this.streakStartMs = timestampMs;
    this.cooldownUntilMs = timestampMs + this.config.cooldownMs;

    return {
      candidateLetter: label,
      confirmedLetter: label,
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
