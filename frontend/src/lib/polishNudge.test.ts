import { describe, expect, it } from "vitest";

import { shouldShowPolishNudge } from "./polishNudge";

const BASE = {
  wordCount: 4,
  msSinceLastWord: 4000,
  dismissedForSentence: false,
  hasPolishResult: false,
};

describe("shouldShowPolishNudge", () => {
  it("shows once the sentence has 4+ words and 4+ seconds have passed", () => {
    expect(shouldShowPolishNudge(BASE)).toBe(true);
    expect(shouldShowPolishNudge({ ...BASE, wordCount: 6, msSinceLastWord: 9000 })).toBe(true);
  });

  it("does not show with fewer than 4 words, no matter how long the gap", () => {
    expect(shouldShowPolishNudge({ ...BASE, wordCount: 3, msSinceLastWord: 60_000 })).toBe(false);
  });

  it("does not show before the 4-second gap has elapsed", () => {
    expect(shouldShowPolishNudge({ ...BASE, msSinceLastWord: 3999 })).toBe(false);
  });

  it("does not show if already dismissed for this sentence", () => {
    expect(shouldShowPolishNudge({ ...BASE, dismissedForSentence: true })).toBe(false);
  });

  it("does not show once a polish result already exists", () => {
    expect(shouldShowPolishNudge({ ...BASE, hasPolishResult: true })).toBe(false);
  });
});
