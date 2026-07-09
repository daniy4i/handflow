"use client";

import { useCallback, useEffect, useState } from "react";

import { DEMO_SCRIPTS, getDemoScript } from "@/src/lib/demoScripts";
import {
  advancePlaybackPosition,
  currentPlaybackToken,
  initialPlaybackPosition,
  isPlaybackComplete,
  playbackProgress,
  type DemoPlaybackPosition,
  type DemoPlaybackToken,
} from "@/src/lib/demoPlayback";
import {
  gestureHoldDurationMs,
  letterHoldDurationMs,
  simulatedConfidence,
  type DemoSpeed,
} from "@/src/lib/demoTiming";
import { useSentenceBuilder } from "@/src/hooks/useSentenceBuilder";
import type { SentenceToken, WordSource } from "@/src/hooks/useWordBuilder";

const LETTER_FLASH_MS = 220;

/**
 * Drives a scripted, timer-based playback of a DemoScript through the same
 * sentenceBuilder reducer real recognition uses — so word/sentence
 * assembly is genuine production logic, and only the *source* of each
 * confirmed letter/gesture (a timer instead of a live classifier) is
 * simulated. AI polish is intentionally NOT handled here — callers should
 * run the real useAIPolish hook against `fullText`, the same as Live Mode,
 * so polish output is always genuine, never faked.
 */
export function useDemoPlayback() {
  const [scriptId, setScriptId] = useState<string | null>(null);
  const [speed, setSpeed] = useState<DemoSpeed>("normal");
  const [isPlaying, setIsPlaying] = useState(false);
  const [isComplete, setIsComplete] = useState(false);
  const [position, setPosition] = useState<DemoPlaybackPosition>(initialPlaybackPosition());
  const [holdProgress, setHoldProgress] = useState(0);
  const [letterFlash, setLetterFlash] = useState("");
  const [currentConfidence, setCurrentConfidence] = useState(simulatedConfidence());

  const sentenceBuilder = useSentenceBuilder<WordSource>();
  const script = scriptId ? getDemoScript(scriptId) : undefined;

  const resetPlayback = useCallback(() => {
    setPosition(initialPlaybackPosition());
    setHoldProgress(0);
    setLetterFlash("");
    setIsComplete(false);
    setIsPlaying(false);
    sentenceBuilder.clearSentence();
  }, [sentenceBuilder]);

  const selectScript = useCallback(
    (id: string) => {
      setScriptId(id);
      resetPlayback();
    },
    [resetPlayback],
  );

  const play = useCallback(() => {
    if (!script) {
      return;
    }

    if (isComplete) {
      setPosition(initialPlaybackPosition());
      setIsComplete(false);
      sentenceBuilder.clearSentence();
    }

    setIsPlaying(true);
  }, [script, isComplete, sentenceBuilder]);

  const pause = useCallback(() => setIsPlaying(false), []);

  // The core playback step. Each run of this effect handles exactly one
  // "step" (one letter/gesture hold, or one word-commit) — the per-frame
  // hold-progress animation inside runs on its own requestAnimationFrame
  // loop rather than re-triggering this effect every frame.
  useEffect(() => {
    if (!isPlaying || !script) {
      return;
    }

    if (isPlaybackComplete(script.words, position)) {
      setIsPlaying(false);
      setIsComplete(true);
      return;
    }

    if (position.stage === "word-gap") {
      const word = script.words[position.wordIndex];
      if (word.type === "gesture") {
        sentenceBuilder.addWholeWord(word.text, simulatedConfidence(), "gesture");
      } else {
        sentenceBuilder.commitWord("spelled");
      }
      setPosition((current) => advancePlaybackPosition(script.words, current));
      return;
    }

    const token = currentPlaybackToken(script.words, position);
    if (!token) {
      setPosition((current) => advancePlaybackPosition(script.words, current));
      return;
    }

    const durationMs =
      token.kind === "gesture" ? gestureHoldDurationMs(speed) : letterHoldDurationMs(speed);
    const startedAt = performance.now();
    // Fixed for the whole hold (real confidence doesn't visibly jitter
    // frame-to-frame during a stable hold either) -- recomputed once per
    // new letter/gesture, not on every animation frame.
    const holdConfidence = simulatedConfidence();
    setCurrentConfidence(holdConfidence);
    let frame = 0;
    let cancelled = false;

    const tick = () => {
      if (cancelled) {
        return;
      }

      const elapsed = performance.now() - startedAt;
      const progress = Math.min(elapsed / durationMs, 1);
      setHoldProgress(progress);

      if (progress >= 1) {
        if (token.kind === "letter") {
          sentenceBuilder.confirmLetter(token.letter, holdConfidence);
          setLetterFlash(token.letter);
          window.setTimeout(() => setLetterFlash(""), LETTER_FLASH_MS);
        }
        setHoldProgress(0);
        setPosition((current) => advancePlaybackPosition(script.words, current));
        return;
      }

      frame = requestAnimationFrame(tick);
    };

    frame = requestAnimationFrame(tick);

    return () => {
      cancelled = true;
      cancelAnimationFrame(frame);
    };
  }, [isPlaying, script, position, speed, sentenceBuilder]);

  const currentToken: DemoPlaybackToken | null = script
    ? currentPlaybackToken(script.words, position)
    : null;

  const progress = script
    ? playbackProgress(script.words, position)
    : { wordsDone: 0, wordsTotal: 0 };

  const sentenceTokens: SentenceToken[] = sentenceBuilder.sentenceEntries.map((entry) => ({
    text: entry.text,
    source: entry.meta ?? "spelled",
    confidence: entry.averageConfidence,
  }));

  return {
    scripts: DEMO_SCRIPTS,
    script,
    scriptId,
    selectScript,
    speed,
    setSpeed,
    isPlaying,
    isComplete,
    play,
    pause,
    reset: resetPlayback,
    holdProgress,
    currentToken,
    letterFlash,
    currentConfidence,
    progress,
    currentWord: sentenceBuilder.currentWord,
    sentenceTokens,
    fullText: sentenceBuilder.rawSentence,
    wordCount: sentenceBuilder.sentenceWords.length,
    averageConfidence: sentenceBuilder.averageConfidence,
  };
}

export type UseDemoPlaybackResult = ReturnType<typeof useDemoPlayback>;
