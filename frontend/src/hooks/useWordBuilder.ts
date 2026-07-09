"use client";

import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import { API_URL } from "@/src/lib/env";
import {
  RecognitionFusion,
  toFusionInput,
  type FusionEngine,
} from "@/src/lib/recognitionFusion";
import {
  GESTURE_STABILIZER,
  LETTER_STABILIZER_NORMAL,
  LETTER_STABILIZER_SPEED,
} from "@/src/lib/recognitionConstants";
import { useSentenceBuilder } from "@/src/hooks/useSentenceBuilder";
import type { UndoResult } from "@/src/lib/sentenceBuilder";

const WORD_TIMEOUT_MS = 2000;
const MAX_SENTENCE_WORDS = 20;
const SPACE_GESTURE = "space";
const DELETE_GESTURE = "del";

type PredictionType = "letter" | "word" | "none" | "letter_in_gesture_mode";
export type WordSource = "spelled" | "gesture" | "quick";

export type SentenceToken = {
  text: string;
  source: WordSource;
  confidence: number;
};

type AutocorrectState = {
  corrected: string;
  changes: string[];
};

type SuggestionSource = "local" | "ai";

type WordBuilderState = {
  currentLetter: string;
  holdProgress: number;
  /** Instantaneous classifier confidence backing the current candidate letter. */
  letterConfidence: number;
  /** Briefly holds the most recently confirmed letter, for a "confirmed" UI pulse. */
  letterFlash: string;
  currentWord: string;
  sentence: string[];
  sentenceTokens: SentenceToken[];
  fullText: string;
  sentenceFull: boolean;
  averageConfidence: number;
  /** Sticky value of the most recently confirmed letter (core state model). */
  lastConfirmedLetter: string;
  /** Timestamp (ms) of the most recent word/sentence state transition. */
  lastUpdatedAt: number;
  suggestions: string[];
  suggestionSource: SuggestionSource;
  gestureFlashWord: string;
  gestureCooldownWord: string;
  gestureCooldownProgress: number;
  speedMode: boolean;
  autocorrect: AutocorrectState;
  clearAll: () => void;
  clearCurrentWord: () => void;
  undo: () => UndoResult;
  addCurrentWordToSentence: () => void;
  loadText: (text: string, options?: { preserveCase?: boolean }) => void;
  acceptSuggestion: (word: string) => void;
  addQuickPhrase: (phrase: string) => void;
  toggleSpeedMode: () => void;
  acceptAutocorrect: () => void;
};

function readSpeedMode() {
  if (typeof window === "undefined") {
    return false;
  }

  return window.localStorage.getItem("handflow.speedMode") === "true";
}

export function useWordBuilder(
  prediction: string,
  confidence: number,
  frameId: number,
  predictionType: PredictionType = "letter",
  mode: "spelling" | "gesture" = "spelling",
  options: {
    /** Which engine produced the current prediction stream. Defaults to
     * the always-on pipeline engines based on prediction type. */
    engine?: Exclude<FusionEngine, "demo">;
    appMode?: "live" | "demo";
    detrEnabled?: boolean;
    frameInferenceEnabled?: boolean;
  } = {},
): WordBuilderState {
  const {
    engine = predictionType === "word" ? "rule_gesture" : "landmark",
    appMode = "live",
    detrEnabled = false,
    frameInferenceEnabled = false,
  } = options;
  const [currentLetter, setCurrentLetter] = useState("");
  const [holdProgress, setHoldProgress] = useState(0);
  const [letterConfidence, setLetterConfidence] = useState(0);
  const [letterFlash, setLetterFlash] = useState("");
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const [suggestionSource, setSuggestionSource] = useState<SuggestionSource>("local");
  const [gestureFlashWord, setGestureFlashWord] = useState("");
  const [gestureCooldownWord, setGestureCooldownWord] = useState("");
  const [gestureCooldownProgress, setGestureCooldownProgress] = useState(0);
  const [speedMode, setSpeedMode] = useState(false);
  const [autocorrect, setAutocorrect] = useState<AutocorrectState>({
    corrected: "",
    changes: [],
  });

  // Core word/sentence state machine. Deliberately source-agnostic: gesture
  // words, quick phrases, and accepted suggestions all land in the sentence
  // through addWholeWord(); this hook only feeds it individually confirmed
  // letters via confirmLetter().
  const sentenceBuilder = useSentenceBuilder<WordSource>({
    autoCommitMs: WORD_TIMEOUT_MS,
    maxWords: MAX_SENTENCE_WORDS,
  });

  const suggestionSelectRef = useRef<{ index: number; startedAt: number } | null>(null);
  const gestureFlashTimerRef = useRef<number | null>(null);
  const gestureCooldownTimerRef = useRef<number | null>(null);
  const letterFlashTimerRef = useRef<number | null>(null);
  // The single normalized fusion layer every engine's predictions pass
  // through (mode validation, thresholds, hold, cooldown, neutral reset,
  // staleness). It owns both temporal stabilizers -- nothing in this hook
  // feeds them directly anymore.
  const fusionRef = useRef(
    new RecognitionFusion({ letter: LETTER_STABILIZER_NORMAL, gesture: GESTURE_STABILIZER }),
  );

  const autocompleteMinLetters = speedMode ? 2 : 3;
  const autocompleteRequestRef = useRef(0);

  const resetHold = useCallback(() => {
    fusionRef.current.resetLetterHold();
    setHoldProgress(0);
    setLetterConfidence(0);
  }, []);

  const flashLetter = useCallback((letter: string) => {
    if (letterFlashTimerRef.current) {
      window.clearTimeout(letterFlashTimerRef.current);
    }

    setLetterFlash(letter);
    letterFlashTimerRef.current = window.setTimeout(() => {
      setLetterFlash("");
      letterFlashTimerRef.current = null;
    }, 350);
  }, []);

  const playWordCue = useCallback(() => {
    if (typeof window === "undefined") {
      return;
    }

    navigator.vibrate?.(24);

    try {
      const AudioContextClass =
        window.AudioContext ||
        (window as typeof window & { webkitAudioContext?: typeof AudioContext })
          .webkitAudioContext;
      if (!AudioContextClass) {
        return;
      }

      const context = new AudioContextClass();
      const oscillator = context.createOscillator();
      const gain = context.createGain();
      oscillator.frequency.value = 660;
      oscillator.type = "sine";
      gain.gain.setValueAtTime(0.0001, context.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.025, context.currentTime + 0.01);
      gain.gain.exponentialRampToValueAtTime(0.0001, context.currentTime + 0.11);
      oscillator.connect(gain);
      gain.connect(context.destination);
      oscillator.start();
      oscillator.stop(context.currentTime + 0.12);
    } catch {
      // Browsers may block audio until a user gesture; haptics still work where supported.
    }
  }, []);

  const flashGestureWord = useCallback((word: string) => {
    if (gestureFlashTimerRef.current) {
      window.clearTimeout(gestureFlashTimerRef.current);
    }

    setGestureFlashWord(word);
    gestureFlashTimerRef.current = window.setTimeout(() => {
      setGestureFlashWord("");
      gestureFlashTimerRef.current = null;
    }, 500);
  }, []);

  const startGestureCooldown = useCallback((word: string) => {
    const startedAt = Date.now();
    const endsAt = startedAt + GESTURE_STABILIZER.cooldownMs;
    setGestureCooldownWord(word);
    setGestureCooldownProgress(1);

    if (gestureCooldownTimerRef.current) {
      window.clearInterval(gestureCooldownTimerRef.current);
    }

    gestureCooldownTimerRef.current = window.setInterval(() => {
      const remaining = Math.max(endsAt - Date.now(), 0);
      setGestureCooldownProgress(remaining / GESTURE_STABILIZER.cooldownMs);

      if (remaining <= 0) {
        setGestureCooldownWord((current) => (current === word ? "" : current));
        setGestureCooldownProgress(0);
        if (gestureCooldownTimerRef.current) {
          window.clearInterval(gestureCooldownTimerRef.current);
          gestureCooldownTimerRef.current = null;
        }
      }
    }, 50);
  }, []);

  const addCurrentWordToSentence = useCallback(() => {
    sentenceBuilder.commitWord("spelled");
    setCurrentLetter("");
    resetHold();
  }, [resetHold, sentenceBuilder]);

  const clearCurrentWord = useCallback(() => {
    sentenceBuilder.clearWord();
    setCurrentLetter("");
    resetHold();
  }, [resetHold, sentenceBuilder]);

  const undo = useCallback(() => sentenceBuilder.undo(), [sentenceBuilder]);

  const clearAll = useCallback(() => {
    if (gestureFlashTimerRef.current) {
      window.clearTimeout(gestureFlashTimerRef.current);
      gestureFlashTimerRef.current = null;
    }
    if (letterFlashTimerRef.current) {
      window.clearTimeout(letterFlashTimerRef.current);
      letterFlashTimerRef.current = null;
    }
    fusionRef.current.resetAll();
    suggestionSelectRef.current = null;
    if (gestureCooldownTimerRef.current) {
      window.clearInterval(gestureCooldownTimerRef.current);
      gestureCooldownTimerRef.current = null;
    }
    setCurrentLetter("");
    setHoldProgress(0);
    setLetterConfidence(0);
    setLetterFlash("");
    sentenceBuilder.clearSentence();
    setSuggestions([]);
    setSuggestionSource("local");
    setGestureFlashWord("");
    setGestureCooldownWord("");
    setGestureCooldownProgress(0);
    setAutocorrect({ corrected: "", changes: [] });
  }, [sentenceBuilder]);

  const acceptSuggestion = useCallback((word: string) => {
    const normalized = word.trim().toUpperCase();

    if (!normalized) {
      return;
    }

    sentenceBuilder.addWholeWord(normalized, 0.9, "spelled");
    setSuggestions([]);
    setSuggestionSource("local");
    resetHold();
  }, [resetHold, sentenceBuilder]);

  const addQuickPhrase = useCallback((phrase: string) => {
    sentenceBuilder.addWholeWord(phrase.trim(), 1, "quick");
    setSuggestions([]);
    setSuggestionSource("local");
    resetHold();
  }, [resetHold, sentenceBuilder]);

  const loadText = useCallback((text: string, options?: { preserveCase?: boolean }) => {
    fusionRef.current.resetLetterHold();
    suggestionSelectRef.current = null;
    setCurrentLetter("");
    setHoldProgress(0);
    setLetterConfidence(0);
    setLetterFlash("");
    const words = text.trim()
      ? text
          .trim()
          .split(/\s+/)
          .slice(0, MAX_SENTENCE_WORDS)
          .map((word) => ({
            text: options?.preserveCase ? word : word.toUpperCase(),
            meta: "spelled" as const,
          }))
      : [];
    sentenceBuilder.loadSentence(words);
    setSuggestions([]);
    setSuggestionSource("local");
  }, [sentenceBuilder]);

  const toggleSpeedMode = useCallback(() => {
    setSpeedMode((current) => {
      const next = !current;
      window.localStorage.setItem("handflow.speedMode", String(next));
      return next;
    });
  }, []);

  const acceptAutocorrect = useCallback(() => {
    if (!autocorrect.corrected) {
      return;
    }

    loadText(autocorrect.corrected);
    setAutocorrect({ corrected: "", changes: [] });
  }, [autocorrect.corrected, loadText]);

  useEffect(() => {
    setSpeedMode(readSpeedMode());
  }, []);

  // Switching between Normal/Speed hold thresholds mid-hold would mix
  // partial progress against a different config, so drop any in-flight
  // candidate letter when the thresholds change.
  useEffect(() => {
    fusionRef.current.setLetterConfig(
      speedMode ? LETTER_STABILIZER_SPEED : LETTER_STABILIZER_NORMAL,
    );
    fusionRef.current.resetLetterHold();
    setCurrentLetter("");
    setHoldProgress(0);
    setLetterConfidence(0);
  }, [speedMode]);

  // Spelling Mode and Gesture Mode must stay independent: switching modes
  // discards any candidate letter/gesture left over from the previous mode.
  useEffect(() => {
    fusionRef.current.resetAll();
    setCurrentLetter("");
    setHoldProgress(0);
    setLetterConfidence(0);
  }, [mode]);

  useEffect(() => {
    return () => {
      if (gestureFlashTimerRef.current) {
        window.clearTimeout(gestureFlashTimerRef.current);
      }
      if (gestureCooldownTimerRef.current) {
        window.clearInterval(gestureCooldownTimerRef.current);
      }
      if (letterFlashTimerRef.current) {
        window.clearTimeout(letterFlashTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (frameId <= 0) {
      return;
    }

    // Suggestion picking via held number gestures is a UI affordance
    // layered on the raw gesture stream -- it selects from an on-screen
    // menu and never produces text, so it deliberately pre-empts fusion.
    if (
      mode === "gesture" &&
      suggestions.length &&
      predictionType === "word" &&
      ["ONE", "TWO", "THREE"].includes(prediction)
    ) {
      const index = prediction === "ONE" ? 0 : prediction === "TWO" ? 1 : 2;
      const now = performance.now();
      const active = suggestionSelectRef.current;

      if (!active || active.index !== index) {
        suggestionSelectRef.current = { index, startedAt: now };
      } else if (now - active.startedAt > 1500 && suggestions[index]) {
        acceptSuggestion(suggestions[index]);
        suggestionSelectRef.current = null;
      }
      return;
    }

    // Every prediction -- landmark letters, rule gestures, DETR gestures --
    // passes through the one normalized fusion layer: staleness, Demo Mode
    // isolation, DETR gating, no-hand reset, mode validation, confidence
    // threshold, gesture neutral-reset, hold duration, and cooldown all
    // live in lib/recognitionFusion.ts. This hook only translates fusion
    // statuses into UI state and consumes "confirmed" events; nothing here
    // (or anywhere) writes to sentenceBuilder except via those events.
    const result = fusionRef.current.process(
      toFusionInput({
        engine,
        prediction,
        confidence,
        frameId,
        predictionType,
        timestampMs: Date.now(),
      }),
      { recognitionMode: mode, appMode, detrEnabled, frameInferenceEnabled },
    );

    switch (result.status) {
      case "no_hand": {
        // Fusion already reset both holds (a hand that briefly disappears
        // and reappears must never stitch two appearances into one
        // continuous hold); clear the corresponding UI.
        suggestionSelectRef.current = null;
        setCurrentLetter("");
        setHoldProgress(0);
        setLetterConfidence(0);
        return;
      }
      case "candidate":
      case "holding": {
        setCurrentLetter(result.label);
        setHoldProgress(result.holdProgress);
        setLetterConfidence(result.confidence);
        if (result.type === "gesture") {
          suggestionSelectRef.current = null;
          setSuggestions([]);
          setSuggestionSource("local");
        }
        return;
      }
      case "cooldown":
      case "reset_required": {
        // Blocked from confirming (cooldown window, or the same gesture
        // re-held without a neutral): show no accumulating candidate.
        setCurrentLetter("");
        setHoldProgress(0);
        setLetterConfidence(result.confidence);
        return;
      }
      case "rejected": {
        if (result.reason === "wrong_mode" && result.type === "gesture") {
          // Gesture stream while in Spelling Mode: clear gesture-side UI
          // leftovers exactly as before the fusion refactor.
          setGestureFlashWord("");
          setGestureCooldownWord("");
          setGestureCooldownProgress(0);
        }
        if (result.reason === "unstable") {
          // A broken hold: drop the stale candidate display.
          suggestionSelectRef.current = null;
          setCurrentLetter("");
          setHoldProgress(0);
          setLetterConfidence(result.confidence);
        }
        // low_confidence / stale_prediction / engine gates: leave current
        // UI untouched; the next accepted frame refreshes it.
        return;
      }
      case "confirmed":
        break;
      default:
        return;
    }

    if (result.type === "gesture") {
      const word = result.label;

      if (word === "STOP" && sentenceBuilder.currentWord.trim()) {
        sentenceBuilder.commitWord("spelled");
        flashGestureWord(word);
        startGestureCooldown(word);
        playWordCue();
        setCurrentLetter("");
        setHoldProgress(0);
        return;
      }

      // Gesture Mode adds whole words directly — it never touches the
      // letter-by-letter spelling state.
      sentenceBuilder.addWholeWord(word, result.confidence, "gesture");
      flashGestureWord(word);
      startGestureCooldown(word);
      playWordCue();
      setCurrentLetter("");
      setHoldProgress(0);
      return;
    }

    const confirmedLetter = result.label;
    flashLetter(confirmedLetter);

    if (confirmedLetter === SPACE_GESTURE.toUpperCase()) {
      sentenceBuilder.commitWord("spelled");
    } else if (confirmedLetter === DELETE_GESTURE.toUpperCase()) {
      // Fingerspelled "delete" reuses the same undo semantics as the Undo
      // button: backspace mid-word, or drop the last committed word once
      // the current word is empty.
      sentenceBuilder.undo();
    } else if (confirmedLetter.length === 1) {
      sentenceBuilder.confirmLetter(confirmedLetter, result.confidence);
    }
  }, [
    acceptSuggestion,
    appMode,
    confidence,
    detrEnabled,
    engine,
    flashGestureWord,
    flashLetter,
    frameId,
    frameInferenceEnabled,
    mode,
    playWordCue,
    prediction,
    predictionType,
    sentenceBuilder,
    startGestureCooldown,
    suggestions,
  ]);

  const sentenceTokens = useMemo<SentenceToken[]>(
    () =>
      sentenceBuilder.sentenceEntries.map((entry) => ({
        text: entry.text,
        source: entry.meta ?? "spelled",
        confidence: entry.averageConfidence,
      })),
    [sentenceBuilder.sentenceEntries],
  );

  useEffect(() => {
    if (sentenceBuilder.currentWord.length < autocompleteMinLetters) {
      setSuggestions([]);
      setSuggestionSource("local");
      return;
    }

    const controller = new AbortController();
    const requestId = autocompleteRequestRef.current + 1;
    autocompleteRequestRef.current = requestId;

    const currentWord = sentenceBuilder.currentWord;
    const rawSentence = sentenceBuilder.rawSentence;

    const runAutocomplete = async () => {
      try {
        const fastResponse = await fetch(`${API_URL}/api/autocomplete`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            partial_word: currentWord,
            sentence_context: rawSentence,
            mode: "fast",
          }),
          signal: controller.signal,
        });
        const fastData = (await fastResponse.json()) as {
          instant?: string[];
        };
        const instantSuggestions = (fastData.instant ?? []).slice(0, 5);

        if (autocompleteRequestRef.current !== requestId) {
          return;
        }

        setSuggestions(instantSuggestions);
        setSuggestionSource("local");

        if (speedMode && instantSuggestions.length === 1 && currentWord.length >= 2) {
          acceptSuggestion(instantSuggestions[0]);
          return;
        }

        if (
          speedMode ||
          (currentWord.length < 2 && instantSuggestions.length < 3)
        ) {
          return;
        }

        const smartResponse = await fetch(`${API_URL}/api/autocomplete`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            partial_word: currentWord,
            sentence_context: rawSentence,
            mode: "smart",
          }),
          signal: controller.signal,
        });
        const smartData = (await smartResponse.json()) as {
          smart?: string[];
        };
        const smartSuggestions = (smartData.smart ?? []).slice(0, 3);

        if (autocompleteRequestRef.current !== requestId || !smartSuggestions.length) {
          return;
        }

        setSuggestions(smartSuggestions);
        setSuggestionSource("ai");
      } catch {
        if (!controller.signal.aborted) {
          setSuggestions([]);
          setSuggestionSource("local");
        }
      }
    };

    void runAutocomplete();

    return () => {
      controller.abort();
    };
  }, [acceptSuggestion, autocompleteMinLetters, sentenceBuilder.currentWord, sentenceBuilder.rawSentence, speedMode]);

  useEffect(() => {
    if (sentenceBuilder.sentenceWords.length < 2) {
      setAutocorrect({ corrected: "", changes: [] });
      return;
    }

    const rawSentence = sentenceBuilder.rawSentence;
    const controller = new AbortController();
    const timeout = window.setTimeout(async () => {
      try {
        const response = await fetch(`${API_URL}/api/autocorrect`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ sentence: rawSentence }),
          signal: controller.signal,
        });
        const data = (await response.json()) as { corrected?: string; changes?: string[] };
        setAutocorrect({
          corrected: data.corrected ?? "",
          changes: data.changes ?? [],
        });
      } catch {
        if (!controller.signal.aborted) {
          setAutocorrect({ corrected: "", changes: [] });
        }
      }
    }, 500);

    return () => {
      controller.abort();
      window.clearTimeout(timeout);
    };
  }, [sentenceBuilder.rawSentence, sentenceBuilder.sentenceWords.length]);

  return {
    currentLetter,
    holdProgress,
    letterConfidence,
    letterFlash,
    currentWord: sentenceBuilder.currentWord,
    sentence: sentenceBuilder.sentenceWords,
    sentenceTokens,
    fullText: sentenceBuilder.rawSentence,
    sentenceFull: sentenceBuilder.isFull,
    averageConfidence: sentenceBuilder.averageConfidence,
    lastConfirmedLetter: sentenceBuilder.lastConfirmedLetter,
    lastUpdatedAt: sentenceBuilder.lastUpdatedAt,
    suggestions,
    suggestionSource,
    gestureFlashWord,
    gestureCooldownWord,
    gestureCooldownProgress,
    speedMode,
    autocorrect,
    clearAll,
    clearCurrentWord,
    undo,
    addCurrentWordToSentence,
    loadText,
    acceptSuggestion,
    addQuickPhrase,
    toggleSpeedMode,
    acceptAutocorrect,
  };
}
