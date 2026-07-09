// Configurable thresholds for the Spelling Mode temporal smoothing layer.
// Tune these to trade off responsiveness against flicker resistance.
export type LetterStabilizerConfig = {
  /** How long (ms) a letter must appear consistently before it is confirmed. */
  minHoldMs: number;
  /** Minimum classifier confidence required for a frame to count toward a hold streak. */
  minConfidence: number;
  /** Minimum time (ms) between two confirmations, even if the same letter is held continuously. */
  cooldownMs: number;
  /** Number of recent predictions retained for stability bookkeeping. */
  windowSize: number;
};

// minHoldMs was 480ms before the backend added a One Euro Filter on raw
// landmarks (see model/landmark_filter.py). That filter directly targets
// the failure mode minHoldMs exists to survive -- momentary label flicker
// from sensor/tracking jitter during a held pose -- so a shorter hold
// should now reach the same confirmed-letter stability. Lowered to 420ms
// (-60ms) as a starting point, NOT validated against a real signing
// session (no physical camera available where this was written) -- if
// confirms start feeling trigger-happy or a genuinely-held letter
// double-fires, raise this back toward 480ms.
export const LETTER_STABILIZER_NORMAL: LetterStabilizerConfig = {
  minHoldMs: 420,
  minConfidence: 0.78,
  cooldownMs: 550,
  windowSize: 10,
};

export const LETTER_STABILIZER_SPEED: LetterStabilizerConfig = {
  minHoldMs: 360,
  minConfidence: 0.78,
  cooldownMs: 420,
  windowSize: 10,
};

// Configurable thresholds for the Gesture Mode temporal smoothing layer.
// Gestures use a longer hold and a stricter confidence floor than letters
// since a wrong whole-word insertion is more disruptive than a wrong letter.
export type GestureStabilizerConfig = {
  /** How long (ms) a gesture must appear consistently before it is confirmed. */
  minHoldMs: number;
  /** Minimum classifier confidence required for a frame to count toward a hold streak. */
  minConfidence: number;
  /** Minimum time (ms) before the same gesture word can be confirmed again. */
  cooldownMs: number;
  /** Number of recent predictions retained for stability bookkeeping. */
  windowSize: number;
};

export const GESTURE_STABILIZER: GestureStabilizerConfig = {
  minHoldMs: 700,
  minConfidence: 0.8,
  cooldownMs: 1500,
  windowSize: 10,
};
