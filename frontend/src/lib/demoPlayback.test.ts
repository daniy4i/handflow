import { describe, expect, it } from "vitest";

import {
  advancePlaybackPosition,
  currentPlaybackToken,
  initialPlaybackPosition,
  isPlaybackComplete,
  playbackProgress,
} from "./demoPlayback";
import type { DemoScriptWord } from "./demoScripts";

const SPELLED_WORDS: DemoScriptWord[] = [
  { type: "spelled", text: "HI" },
  { type: "spelled", text: "YOU" },
];

const GESTURE_WORDS: DemoScriptWord[] = [{ type: "gesture", text: "I LOVE YOU" }];

const MIXED_WORDS: DemoScriptWord[] = [
  { type: "spelled", text: "GO" },
  { type: "gesture", text: "I LOVE YOU" },
  { type: "spelled", text: "NOW" },
];

describe("initialPlaybackPosition", () => {
  it("starts at the first word, first letter, letter stage", () => {
    expect(initialPlaybackPosition()).toEqual({ wordIndex: 0, letterIndex: 0, stage: "letter" });
  });
});

describe("currentPlaybackToken + advancePlaybackPosition over a spelled word sequence", () => {
  it("walks every letter of every word in order, then commits at each word boundary", () => {
    let position = initialPlaybackPosition();
    const seen: string[] = [];

    // "HI" -> "YOU" = 2 + 3 = 5 letters, plus 2 word-gap steps = 7 steps total.
    for (let i = 0; i < 20 && !isPlaybackComplete(SPELLED_WORDS, position); i += 1) {
      const token = currentPlaybackToken(SPELLED_WORDS, position);
      if (token?.kind === "letter") {
        seen.push(token.letter);
      }
      position = advancePlaybackPosition(SPELLED_WORDS, position);
    }

    expect(seen).toEqual(["H", "I", "Y", "O", "U"]);
    expect(isPlaybackComplete(SPELLED_WORDS, position)).toBe(true);
  });

  it("returns null from currentPlaybackToken during the word-gap step", () => {
    // After "HI"'s 2nd letter, the next step is a word-gap before "YOU" starts.
    let position = initialPlaybackPosition();
    position = advancePlaybackPosition(SPELLED_WORDS, position); // H -> I
    position = advancePlaybackPosition(SPELLED_WORDS, position); // I -> word-gap

    expect(position.stage).toBe("word-gap");
    expect(currentPlaybackToken(SPELLED_WORDS, position)).toBeNull();
  });

  it("never advances past a completed sequence", () => {
    let position = initialPlaybackPosition();
    for (let i = 0; i < 50; i += 1) {
      position = advancePlaybackPosition(SPELLED_WORDS, position);
    }
    const finalPosition = position;
    expect(advancePlaybackPosition(SPELLED_WORDS, finalPosition)).toEqual(finalPosition);
  });
});

describe("gesture words", () => {
  it("confirms as a single unit — one token, immediately followed by a word-gap", () => {
    const position = initialPlaybackPosition();
    const token = currentPlaybackToken(GESTURE_WORDS, position);

    expect(token).toEqual({ kind: "gesture", text: "I LOVE YOU", wordIndex: 0 });

    const next = advancePlaybackPosition(GESTURE_WORDS, position);
    expect(next.stage).toBe("word-gap");
    expect(next.wordIndex).toBe(0);
  });

  it("completes after the single gesture word's word-gap step", () => {
    let position = initialPlaybackPosition();
    position = advancePlaybackPosition(GESTURE_WORDS, position); // letter -> word-gap
    position = advancePlaybackPosition(GESTURE_WORDS, position); // word-gap -> next word

    expect(isPlaybackComplete(GESTURE_WORDS, position)).toBe(true);
  });
});

describe("mixed spelled + gesture sequence", () => {
  it("spells GO, confirms I LOVE YOU as one unit, then spells NOW", () => {
    let position = initialPlaybackPosition();
    const letters: string[] = [];
    const gestures: string[] = [];

    for (let i = 0; i < 30 && !isPlaybackComplete(MIXED_WORDS, position); i += 1) {
      const token = currentPlaybackToken(MIXED_WORDS, position);
      if (token?.kind === "letter") {
        letters.push(token.letter);
      } else if (token?.kind === "gesture") {
        gestures.push(token.text);
      }
      position = advancePlaybackPosition(MIXED_WORDS, position);
    }

    expect(letters).toEqual(["G", "O", "N", "O", "W"]);
    expect(gestures).toEqual(["I LOVE YOU"]);
  });
});

describe("playbackProgress", () => {
  it("reports 0 of N words done at the start", () => {
    expect(playbackProgress(SPELLED_WORDS, initialPlaybackPosition())).toEqual({
      wordsDone: 0,
      wordsTotal: 2,
    });
  });

  it("reports all words done once complete", () => {
    let position = initialPlaybackPosition();
    for (let i = 0; i < 20; i += 1) {
      position = advancePlaybackPosition(SPELLED_WORDS, position);
    }
    expect(playbackProgress(SPELLED_WORDS, position)).toEqual({ wordsDone: 2, wordsTotal: 2 });
  });
});
