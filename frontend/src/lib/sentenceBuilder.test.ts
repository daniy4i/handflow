import { describe, expect, it } from "vitest";

import {
  createInitialSentenceBuilderState,
  previewUndo,
  selectAverageConfidence,
  selectCurrentWord,
  selectRawSentence,
  selectSentenceWords,
  sentenceBuilderReducer,
  type SentenceBuilderState,
} from "./sentenceBuilder";

type Meta = "spelled" | "gesture" | "quick";

function confirmLetter(
  state: SentenceBuilderState<Meta>,
  letter: string,
  confidence: number,
  timestamp: number,
) {
  return sentenceBuilderReducer(state, { type: "CONFIRM_LETTER", letter, confidence, timestamp });
}

function spellWord(
  state: SentenceBuilderState<Meta>,
  word: string,
  confidence: number,
  startTimestamp: number,
) {
  return word
    .split("")
    .reduce(
      (acc, letter, index) => confirmLetter(acc, letter, confidence, startTimestamp + index),
      state,
    );
}

describe("sentenceBuilderReducer", () => {
  it("appends confirmed letters to the current word and tracks the last confirmed letter", () => {
    let state = createInitialSentenceBuilderState<Meta>();
    state = confirmLetter(state, "H", 0.9, 100);
    state = confirmLetter(state, "I", 0.85, 200);

    expect(selectCurrentWord(state)).toBe("HI");
    expect(state.lastConfirmedLetter).toBe("I");
    expect(state.lastUpdatedAt).toBe(200);
  });

  it("ignores an empty-letter confirmation", () => {
    const state = createInitialSentenceBuilderState<Meta>();
    const next = confirmLetter(state, "", 0.9, 100);

    expect(next).toBe(state);
  });

  it("commits the current word into the sentence on COMMIT_WORD (manual Add Word)", () => {
    let state = createInitialSentenceBuilderState<Meta>();
    state = spellWord(state, "HI", 0.9, 100);
    state = sentenceBuilderReducer(state, { type: "COMMIT_WORD", meta: "spelled", timestamp: 300 });

    expect(selectCurrentWord(state)).toBe("");
    expect(selectSentenceWords(state)).toEqual(["HI"]);
    expect(state.sentenceWords[0].meta).toBe("spelled");
  });

  it("is a no-op COMMIT_WORD (auto-commit) when there is no current word", () => {
    const state = createInitialSentenceBuilderState<Meta>();
    const next = sentenceBuilderReducer(state, { type: "COMMIT_WORD", timestamp: 100 });

    expect(next).toBe(state);
  });

  it("adds a whole word directly (Gesture Mode / quick phrase) without touching letter state", () => {
    let state = createInitialSentenceBuilderState<Meta>();
    state = spellWord(state, "H", 0.9, 100); // partial spelling in progress
    state = sentenceBuilderReducer(state, {
      type: "ADD_WHOLE_WORD",
      word: "HELLO",
      confidence: 0.95,
      meta: "gesture",
      timestamp: 500,
    });

    expect(selectSentenceWords(state)).toEqual(["HELLO"]);
    expect(selectCurrentWord(state)).toBe(""); // in-progress spelling was discarded
    expect(state.sentenceWords[0].meta).toBe("gesture");
  });

  it("does not add an empty whole-word prediction", () => {
    const state = createInitialSentenceBuilderState<Meta>();
    const next = sentenceBuilderReducer(state, {
      type: "ADD_WHOLE_WORD",
      word: "   ",
      confidence: 0.95,
      meta: "gesture",
      timestamp: 500,
    });

    expect(next).toBe(state);
  });

  it("loading a sentence drops empty words and preserves explicit word source metadata", () => {
    let state = createInitialSentenceBuilderState<Meta>();
    state = sentenceBuilderReducer(state, {
      type: "LOAD_SENTENCE",
      words: [
        { text: "  hello  ", meta: "spelled" },
        { text: " ", meta: "gesture" },
        { text: "GOOD", meta: "gesture" },
      ],
      timestamp: 100,
    });

    expect(selectSentenceWords(state)).toEqual(["hello", "GOOD"]);
    expect(state.sentenceWords.map((word) => word.meta)).toEqual(["spelled", "gesture"]);
  });

  it("preserves sentence order across multiple word additions", () => {
    let state = createInitialSentenceBuilderState<Meta>();
    state = spellWord(state, "HI", 0.9, 100);
    state = sentenceBuilderReducer(state, { type: "COMMIT_WORD", meta: "spelled", timestamp: 300 });
    state = sentenceBuilderReducer(state, {
      type: "ADD_WHOLE_WORD",
      word: "THERE",
      confidence: 0.9,
      meta: "gesture",
      timestamp: 400,
    });
    state = spellWord(state, "BOB", 0.9, 500);
    state = sentenceBuilderReducer(state, { type: "COMMIT_WORD", meta: "spelled", timestamp: 800 });

    expect(selectSentenceWords(state)).toEqual(["HI", "THERE", "BOB"]);
    expect(selectRawSentence(state)).toBe("HI THERE BOB");
  });

  it("undo removes the last letter while a word is being spelled", () => {
    let state = createInitialSentenceBuilderState<Meta>();
    state = spellWord(state, "HI", 0.9, 100);

    expect(previewUndo(state)).toBe("letter");

    state = sentenceBuilderReducer(state, { type: "UNDO", timestamp: 300 });

    expect(selectCurrentWord(state)).toBe("H");
  });

  it("undo removes the last sentence word once the current word is empty", () => {
    let state = createInitialSentenceBuilderState<Meta>();
    state = spellWord(state, "HI", 0.9, 100);
    state = sentenceBuilderReducer(state, { type: "COMMIT_WORD", meta: "spelled", timestamp: 300 });
    state = sentenceBuilderReducer(state, {
      type: "ADD_WHOLE_WORD",
      word: "THERE",
      confidence: 0.9,
      meta: "gesture",
      timestamp: 400,
    });

    expect(previewUndo(state)).toBe("word");

    state = sentenceBuilderReducer(state, { type: "UNDO", timestamp: 500 });

    expect(selectSentenceWords(state)).toEqual(["HI"]);
  });

  it("undo is a no-op when both the current word and sentence are empty", () => {
    const state = createInitialSentenceBuilderState<Meta>();

    expect(previewUndo(state)).toBe("none");

    const next = sentenceBuilderReducer(state, { type: "UNDO", timestamp: 100 });

    expect(next).toBe(state);
  });

  it("clears only the current word, leaving the sentence intact", () => {
    let state = createInitialSentenceBuilderState<Meta>();
    state = spellWord(state, "HI", 0.9, 100);
    state = sentenceBuilderReducer(state, { type: "COMMIT_WORD", meta: "spelled", timestamp: 300 });
    state = spellWord(state, "BO", 0.9, 400);

    state = sentenceBuilderReducer(state, { type: "CLEAR_WORD", timestamp: 500 });

    expect(selectCurrentWord(state)).toBe("");
    expect(selectSentenceWords(state)).toEqual(["HI"]);
  });

  it("clears the entire sentence and current word", () => {
    let state = createInitialSentenceBuilderState<Meta>();
    state = spellWord(state, "HI", 0.9, 100);
    state = sentenceBuilderReducer(state, { type: "COMMIT_WORD", meta: "spelled", timestamp: 300 });
    state = spellWord(state, "BO", 0.9, 400);

    state = sentenceBuilderReducer(state, { type: "CLEAR_SENTENCE", timestamp: 500 });

    expect(selectCurrentWord(state)).toBe("");
    expect(selectSentenceWords(state)).toEqual([]);
    expect(state.lastConfirmedLetter).toBe("");
  });

  it("loads a full sentence in bulk, replacing prior state", () => {
    let state = createInitialSentenceBuilderState<Meta>();
    state = spellWord(state, "X", 0.9, 100);

    state = sentenceBuilderReducer(state, {
      type: "LOAD_SENTENCE",
      words: [
        { text: "hello", meta: "spelled" },
        { text: "world", meta: "spelled" },
      ],
      timestamp: 200,
    });

    expect(selectSentenceWords(state)).toEqual(["hello", "world"]);
    expect(selectCurrentWord(state)).toBe("");
  });

  it("tracks confidence per letter and computes a per-word average confidence", () => {
    let state = createInitialSentenceBuilderState<Meta>();
    state = confirmLetter(state, "H", 0.8, 100);
    state = confirmLetter(state, "I", 1.0, 200);
    state = sentenceBuilderReducer(state, { type: "COMMIT_WORD", meta: "spelled", timestamp: 300 });

    expect(state.sentenceWords[0].letters).toEqual([
      { letter: "H", confidence: 0.8 },
      { letter: "I", confidence: 1.0 },
    ]);
    expect(state.sentenceWords[0].averageConfidence).toBeCloseTo(0.9);
  });

  it("computes sentence-level average confidence across committed words", () => {
    let state = createInitialSentenceBuilderState<Meta>();
    state = spellWord(state, "HI", 0.8, 100); // avg 0.8
    state = sentenceBuilderReducer(state, { type: "COMMIT_WORD", meta: "spelled", timestamp: 300 });
    state = sentenceBuilderReducer(state, {
      type: "ADD_WHOLE_WORD",
      word: "THERE",
      confidence: 1.0,
      meta: "gesture",
      timestamp: 400,
    });

    expect(selectAverageConfidence(state)).toBeCloseTo(0.9);
  });

  it("defaults average confidence to 1 for an empty sentence", () => {
    const state = createInitialSentenceBuilderState<Meta>();

    expect(selectAverageConfidence(state)).toBe(1);
  });
});
