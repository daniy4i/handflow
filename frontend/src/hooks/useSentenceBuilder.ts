"use client";

import { useCallback, useEffect, useMemo, useReducer, useRef } from "react";

import {
  createInitialSentenceBuilderState,
  previewUndo,
  selectAverageConfidence,
  selectCurrentWord,
  selectRawSentence,
  selectSentenceWords,
  sentenceBuilderReducer,
  type SentenceWordEntry,
  type UndoResult,
} from "@/src/lib/sentenceBuilder";

export type UseSentenceBuilderOptions = {
  /** Auto-commit the current word if no new letter arrives within this many ms. Omit to disable. */
  autoCommitMs?: number;
  /** Refuses further word commits once the sentence reaches this length. Omit for no cap. */
  maxWords?: number;
};

export type SentenceBuilderApi<TMeta = unknown> = {
  currentWord: string;
  sentenceWords: string[];
  sentenceEntries: SentenceWordEntry<TMeta>[];
  rawSentence: string;
  averageConfidence: number;
  lastConfirmedLetter: string;
  lastUpdatedAt: number;
  isFull: boolean;
  confirmLetter: (letter: string, confidence: number) => void;
  /** Manual "Add Word": commits the current word. Returns false if there was nothing to commit. */
  commitWord: (meta?: TMeta) => boolean;
  /** Gesture Mode / quick phrases / accepted suggestions: adds a whole word directly. */
  addWholeWord: (word: string, confidence: number, meta?: TMeta) => boolean;
  /** Last letter if mid-word, otherwise last sentence word. Returns what was removed. */
  undo: () => UndoResult;
  clearWord: () => void;
  clearSentence: () => void;
  loadSentence: (words: { text: string; meta?: TMeta }[]) => void;
};

export function useSentenceBuilder<TMeta = unknown>(
  options: UseSentenceBuilderOptions = {},
): SentenceBuilderApi<TMeta> {
  const { autoCommitMs, maxWords } = options;
  const [state, dispatch] = useReducer(
    sentenceBuilderReducer<TMeta>,
    undefined,
    createInitialSentenceBuilderState<TMeta>,
  );

  // Action callbacks read this ref instead of `state` so they can report
  // what happened (e.g. "was there a word to commit?") synchronously,
  // without waiting for a re-render — mirroring the imperative-snapshot
  // pattern used by the letter stabilizer.
  const stateRef = useRef(state);
  stateRef.current = state;

  const hasRoomForMoreWords = useCallback(() => {
    return maxWords === undefined || stateRef.current.sentenceWords.length < maxWords;
  }, [maxWords]);

  const confirmLetter = useCallback((letter: string, confidence: number) => {
    dispatch({ type: "CONFIRM_LETTER", letter, confidence, timestamp: Date.now() });
  }, []);

  const commitWord = useCallback(
    (meta?: TMeta) => {
      const hasWord = stateRef.current.currentWordLetters.length > 0;
      if (!hasWord || !hasRoomForMoreWords()) {
        return false;
      }

      dispatch({ type: "COMMIT_WORD", meta, timestamp: Date.now() });
      return true;
    },
    [hasRoomForMoreWords],
  );

  const addWholeWord = useCallback(
    (word: string, confidence: number, meta?: TMeta) => {
      if (!word.trim() || !hasRoomForMoreWords()) {
        return false;
      }

      dispatch({ type: "ADD_WHOLE_WORD", word, confidence, meta, timestamp: Date.now() });
      return true;
    },
    [hasRoomForMoreWords],
  );

  const undo = useCallback((): UndoResult => {
    const result = previewUndo(stateRef.current);
    if (result !== "none") {
      dispatch({ type: "UNDO", timestamp: Date.now() });
    }
    return result;
  }, []);

  const clearWord = useCallback(() => {
    dispatch({ type: "CLEAR_WORD", timestamp: Date.now() });
  }, []);

  const clearSentence = useCallback(() => {
    dispatch({ type: "CLEAR_SENTENCE", timestamp: Date.now() });
  }, []);

  const loadSentence = useCallback((words: { text: string; meta?: TMeta }[]) => {
    dispatch({ type: "LOAD_SENTENCE", words, timestamp: Date.now() });
  }, []);

  // Requirement: auto-commit the current word if no new letter is confirmed
  // within autoCommitMs. Re-armed on every letter (lastUpdatedAt changes) and
  // disarmed once the word is empty (nothing to commit).
  useEffect(() => {
    if (!autoCommitMs || state.currentWordLetters.length === 0) {
      return;
    }

    const timer = window.setTimeout(() => {
      commitWord();
    }, autoCommitMs);

    return () => window.clearTimeout(timer);
  }, [autoCommitMs, commitWord, state.currentWordLetters.length, state.lastUpdatedAt]);

  // Memoized: without this, callers that put the whole returned object in a
  // useEffect/useMemo dependency array (e.g. useDemoPlayback's playback
  // timer) would see a "changed" dependency on every render even when
  // `state` hasn't actually transitioned -- every function property below
  // is already stable via useCallback, so the only thing making the
  // previous plain-object-literal return unstable was the object wrapper
  // itself. Confirmed by hand: without this memoization, Demo Mode's
  // per-letter hold timer never accumulated more than a few ms of real
  // elapsed time before its effect (which depends on this object) got torn
  // down and re-initialized by the next incidental render.
  return useMemo(
    () => ({
      currentWord: selectCurrentWord(state),
      sentenceWords: selectSentenceWords(state),
      sentenceEntries: state.sentenceWords,
      rawSentence: selectRawSentence(state),
      averageConfidence: selectAverageConfidence(state),
      lastConfirmedLetter: state.lastConfirmedLetter,
      lastUpdatedAt: state.lastUpdatedAt,
      isFull: maxWords !== undefined && state.sentenceWords.length >= maxWords,
      confirmLetter,
      commitWord,
      addWholeWord,
      undo,
      clearWord,
      clearSentence,
      loadSentence,
    }),
    [
      state,
      maxWords,
      confirmLetter,
      commitWord,
      addWholeWord,
      undo,
      clearWord,
      clearSentence,
      loadSentence,
    ],
  );
}
