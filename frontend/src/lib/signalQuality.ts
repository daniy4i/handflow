export type SignalLevel = {
  label: string;
  blocks: number;
  color: string;
};

export const TIP_CARD_THRESHOLD = 0.65;
export const STRONG_SIGNAL_THRESHOLD = 0.85;

/**
 * Maps a rolling stability score (see SessionAccuracyTracker on the
 * backend) to a 5-block signal meter reading. Boundaries match the ranges
 * in the HANDFLOW product spec: Excellent >0.85, Good 0.70-0.85, Fair
 * 0.50-0.70, Poor 0.30-0.50, Weak <0.30.
 */
export function signalLevelFor(stabilityScore: number | null): SignalLevel {
  if (stabilityScore === null) {
    return { label: "Calibrating", blocks: 0, color: "#666666" };
  }
  if (stabilityScore > 0.85) {
    return { label: "Excellent", blocks: 5, color: "#22C55E" };
  }
  if (stabilityScore >= 0.7) {
    return { label: "Good", blocks: 4, color: "#22C55E" };
  }
  if (stabilityScore >= 0.5) {
    return { label: "Fair", blocks: 3, color: "#EAB308" };
  }
  if (stabilityScore >= 0.3) {
    return { label: "Poor", blocks: 2, color: "#F97316" };
  }
  return { label: "Weak", blocks: 1, color: "#EF4444" };
}
