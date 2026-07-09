// Pure state machine for stepping through a DemoScript's words one letter
// (or one whole gesture) at a time. No timers, no React — see
// useDemoPlayback.ts for the timer-driven wrapper that animates hold
// progress and drives this forward. Kept pure and separate so the
// step-sequencing logic (which is easy to get off-by-one wrong) is
// directly testable.

import type { DemoScriptWord } from "./demoScripts";

export type DemoPlaybackPosition = {
  wordIndex: number;
  letterIndex: number;
  /** "letter": mid-hold on the current letter/gesture. "word-gap": that
   * word's hold just finished and it's about to be committed. */
  stage: "letter" | "word-gap";
};

export type DemoPlaybackToken =
  | { kind: "letter"; letter: string; wordIndex: number; letterIndex: number }
  | { kind: "gesture"; text: string; wordIndex: number };

export function initialPlaybackPosition(): DemoPlaybackPosition {
  return { wordIndex: 0, letterIndex: 0, stage: "letter" };
}

export function isPlaybackComplete(
  words: DemoScriptWord[],
  position: DemoPlaybackPosition,
): boolean {
  return position.wordIndex >= words.length;
}

/** What should currently be "held" — null once playback is complete, or
 * during the brief word-gap step (nothing new is being held then). */
export function currentPlaybackToken(
  words: DemoScriptWord[],
  position: DemoPlaybackPosition,
): DemoPlaybackToken | null {
  if (isPlaybackComplete(words, position) || position.stage !== "letter") {
    return null;
  }

  const word = words[position.wordIndex];

  if (word.type === "gesture") {
    return { kind: "gesture", text: word.text, wordIndex: position.wordIndex };
  }

  return {
    kind: "letter",
    letter: word.text[position.letterIndex] ?? "",
    wordIndex: position.wordIndex,
    letterIndex: position.letterIndex,
  };
}

export function advancePlaybackPosition(
  words: DemoScriptWord[],
  position: DemoPlaybackPosition,
): DemoPlaybackPosition {
  if (isPlaybackComplete(words, position)) {
    return position;
  }

  const word = words[position.wordIndex];

  if (position.stage === "letter") {
    // Gesture words confirm as a single unit — no per-letter stepping.
    if (word.type === "gesture") {
      return { ...position, stage: "word-gap" };
    }

    const isLastLetterOfWord = position.letterIndex + 1 >= word.text.length;
    if (isLastLetterOfWord) {
      return { ...position, stage: "word-gap" };
    }

    return { ...position, letterIndex: position.letterIndex + 1 };
  }

  // stage === "word-gap": that word is done, move on to the next one.
  return { wordIndex: position.wordIndex + 1, letterIndex: 0, stage: "letter" };
}

export function playbackProgress(
  words: DemoScriptWord[],
  position: DemoPlaybackPosition,
): { wordsDone: number; wordsTotal: number } {
  return {
    wordsDone: Math.min(position.wordIndex, words.length),
    wordsTotal: words.length,
  };
}
