export type DemoSpeed = "slow" | "normal" | "fast";

// Product-spec hold durations per letter/gesture at each speed setting.
export const DEMO_LETTER_HOLD_MS: Record<DemoSpeed, number> = {
  slow: 1200,
  normal: 600,
  fast: 250,
};

export const DEMO_GESTURE_HOLD_MULTIPLIER = 1.6;

export function letterHoldDurationMs(speed: DemoSpeed): number {
  return DEMO_LETTER_HOLD_MS[speed];
}

export function gestureHoldDurationMs(speed: DemoSpeed): number {
  return Math.round(DEMO_LETTER_HOLD_MS[speed] * DEMO_GESTURE_HOLD_MULTIPLIER);
}

/**
 * Rough estimated total playback time for a script at a given speed, shown
 * on its phrase-picker card. Sums each word's hold duration (letters count
 * once per character, a gesture word counts once) -- doesn't account for
 * the brief word-gap pause between words, which is negligible next to the
 * hold durations themselves.
 */
export function estimatedDemoDurationMs(
  words: { type: "spelled" | "gesture"; text: string }[],
  speed: DemoSpeed,
): number {
  return words.reduce((total, word) => {
    if (word.type === "gesture") {
      return total + gestureHoldDurationMs(speed);
    }
    return total + word.text.length * letterHoldDurationMs(speed);
  }, 0);
}

/** A realistic-looking but never-perfect confidence, so the simulated
 * confidence meter doesn't sit at a suspicious flat 100% — Demo Mode is
 * honest about being simulated, but the simulated *numbers* should still
 * look like plausible model output, not an obviously fake constant. */
export function simulatedConfidence(): number {
  return 0.93 + Math.random() * 0.06;
}
