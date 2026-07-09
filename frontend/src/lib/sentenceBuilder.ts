/**
 * Source-agnostic sentence state machine.
 *
 * Accepts letter confirmations and whole-word insertions from any source
 * (live classifier, gesture mode, demo playback, quick phrases, accepted
 * suggestions) and maintains the canonical sentence state. This is a pure
 * reducer: no timers, no network calls, no DOM, and no side effects, which
 * keeps the word-building behavior fully testable.
 *
 * Actions:
 * - CONFIRM_LETTER
 * - COMMIT_WORD
 * - ADD_WHOLE_WORD
 * - UNDO
 * - CLEAR_WORD
 * - CLEAR_SENTENCE
 * - LOAD_SENTENCE
 *
 * An optional opaque `meta` value can be attached when committing a word
 * (for example `"spelled" | "gesture" | "quick"`) as a passthrough label
 * for the UI. The reducer never branches on it.
 */

export type LetterEntry = {
  letter: string;
  confidence: number;
};

export type SentenceWordEntry<TMeta = unknown> = {
  text: string;
  letters: LetterEntry[];
  averageConfidence: number;
  meta?: TMeta;
};

export type SentenceBuilderState<TMeta = unknown> = {
  currentWordLetters: LetterEntry[];
  sentenceWords: SentenceWordEntry<TMeta>[];
  lastConfirmedLetter: string;
  lastUpdatedAt: number;
};

export type SentenceBuilderAction<TMeta = unknown> =
  | { type: "CONFIRM_LETTER"; letter: string; confidence: number; timestamp: number }
  | { type: "COMMIT_WORD"; meta?: TMeta; timestamp: number }
  | { type: "ADD_WHOLE_WORD"; word: string; confidence: number; meta?: TMeta; timestamp: number }
  | { type: "UNDO"; timestamp: number }
  | { type: "CLEAR_WORD"; timestamp: number }
  | { type: "CLEAR_SENTENCE"; timestamp: number }
  | { type: "LOAD_SENTENCE"; words: { text: string; meta?: TMeta }[]; timestamp: number };

export type UndoResult = "letter" | "word" | "none";

export function createInitialSentenceBuilderState<TMeta = unknown>(): SentenceBuilderState<TMeta> {
  return {
    currentWordLetters: [],
    sentenceWords: [],
    lastConfirmedLetter: "",
    lastUpdatedAt: 0,
  };
}

function averageOf(entries: LetterEntry[]): number {
  if (!entries.length) {
    return 0;
  }

  return entries.reduce((total, entry) => total + entry.confidence, 0) / entries.length;
}

/** Predicts what `UNDO` would do, without dispatching — used by callers that
 * need to know whether a letter or a whole word was removed. */
export function previewUndo<TMeta>(state: SentenceBuilderState<TMeta>): UndoResult {
  if (state.currentWordLetters.length > 0) {
    return "letter";
  }

  if (state.sentenceWords.length > 0) {
    return "word";
  }

  return "none";
}

export function sentenceBuilderReducer<TMeta = unknown>(
  state: SentenceBuilderState<TMeta>,
  action: SentenceBuilderAction<TMeta>,
): SentenceBuilderState<TMeta> {
  switch (action.type) {
    case "CONFIRM_LETTER": {
      if (!action.letter) {
        return state;
      }

      return {
        ...state,
        currentWordLetters: [
          ...state.currentWordLetters,
          { letter: action.letter, confidence: action.confidence },
        ],
        lastConfirmedLetter: action.letter,
        lastUpdatedAt: action.timestamp,
      };
    }

    case "COMMIT_WORD": {
      if (state.currentWordLetters.length === 0) {
        return state;
      }

      const text = state.currentWordLetters.map((entry) => entry.letter).join("");
      const wordEntry: SentenceWordEntry<TMeta> = {
        text,
        letters: state.currentWordLetters,
        averageConfidence: averageOf(state.currentWordLetters),
        meta: action.meta,
      };

      return {
        ...state,
        currentWordLetters: [],
        sentenceWords: [...state.sentenceWords, wordEntry],
        lastUpdatedAt: action.timestamp,
      };
    }

    case "ADD_WHOLE_WORD": {
      const text = action.word.trim();
      if (!text) {
        return state;
      }

      const wordEntry: SentenceWordEntry<TMeta> = {
        text,
        letters: [{ letter: text, confidence: action.confidence }],
        averageConfidence: action.confidence,
        meta: action.meta,
      };

      return {
        ...state,
        currentWordLetters: [],
        sentenceWords: [...state.sentenceWords, wordEntry],
        lastUpdatedAt: action.timestamp,
      };
    }

    case "UNDO": {
      const result = previewUndo(state);

      if (result === "letter") {
        return {
          ...state,
          currentWordLetters: state.currentWordLetters.slice(0, -1),
          lastUpdatedAt: action.timestamp,
        };
      }

      if (result === "word") {
        return {
          ...state,
          sentenceWords: state.sentenceWords.slice(0, -1),
          lastUpdatedAt: action.timestamp,
        };
      }

      return state;
    }

    case "CLEAR_WORD": {
      if (state.currentWordLetters.length === 0) {
        return state;
      }

      return {
        ...state,
        currentWordLetters: [],
        lastUpdatedAt: action.timestamp,
      };
    }

    case "CLEAR_SENTENCE": {
      return {
        currentWordLetters: [],
        sentenceWords: [],
        lastConfirmedLetter: "",
        lastUpdatedAt: action.timestamp,
      };
    }

    case "LOAD_SENTENCE": {
      return {
        currentWordLetters: [],
        sentenceWords: action.words
          .map((word) => ({ text: word.text.trim(), meta: word.meta }))
          .filter((word) => word.text.length > 0)
          .map((word) => ({
            text: word.text,
            letters: [{ letter: word.text, confidence: 1 }],
            averageConfidence: 1,
            meta: word.meta,
          })),
        lastConfirmedLetter: "",
        lastUpdatedAt: action.timestamp,
      };
    }

    default:
      return state;
  }
}

export function selectCurrentWord<TMeta>(state: SentenceBuilderState<TMeta>): string {
  return state.currentWordLetters.map((entry) => entry.letter).join("");
}

export function selectSentenceWords<TMeta>(state: SentenceBuilderState<TMeta>): string[] {
  return state.sentenceWords.map((entry) => entry.text);
}

export function selectRawSentence<TMeta>(state: SentenceBuilderState<TMeta>): string {
  return selectSentenceWords(state).join(" ");
}

export function selectAverageConfidence<TMeta>(state: SentenceBuilderState<TMeta>): number {
  if (!state.sentenceWords.length) {
    return 1;
  }

  return (
    state.sentenceWords.reduce((total, entry) => total + entry.averageConfidence, 0) /
    state.sentenceWords.length
  );
}
