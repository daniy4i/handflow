export type PolishNudgeInput = {
  wordCount: number;
  msSinceLastWord: number;
  dismissedForSentence: boolean;
  hasPolishResult: boolean;
};

/**
 * Decides whether to show the floating "Ready to polish?" nudge card (see
 * TranslateExperience's CHANGE 1 wiring): once a sentence has 4+ words and
 * the user hasn't added a new word in 4 real seconds, unless they already
 * dismissed it for this sentence or a polish result already exists.
 */
export function shouldShowPolishNudge({
  wordCount,
  msSinceLastWord,
  dismissedForSentence,
  hasPolishResult,
}: PolishNudgeInput): boolean {
  if (dismissedForSentence || hasPolishResult) {
    return false;
  }

  return wordCount >= 4 && msSinceLastWord >= 4000;
}
