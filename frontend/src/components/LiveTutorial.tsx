"use client";

import { useEffect } from "react";

import {
  ILYIcon,
  ThumbsDownIcon,
  ThumbsUpIcon,
} from "@/src/components/GestureIcons";
import type { RecognitionMode } from "@/src/hooks/useHandFlowPipeline";

export type LiveTutorialStep = 1 | 2 | 3 | 4 | 5 | 6;

type LiveTutorialProps = {
  isOpen: boolean;
  step: LiveTutorialStep;
  recognitionMode: RecognitionMode;
  gestureFlashWord: string;
  currentLetter: string;
  currentWord: string;
  holdProgress: number;
  onStepChange: (step: LiveTutorialStep) => void;
  onComplete: () => void;
  onDismiss: () => void;
};

function stepBanner(step: LiveTutorialStep) {
  if (step === 1) {
    return "👋 Welcome to HANDFLOW — Switch to Gesture Mode to start";
  }
  if (step === 2) {
    return "👍 Try: Thumbs UP for GOOD  |  👎 Thumbs DOWN for BAD";
  }
  if (step === 3) {
    return "🤟 Try: I LOVE YOU — extend thumb + index + pinky";
  }
  if (step === 4) {
    return "✍️ Switch to Spelling Mode to type words letter by letter";
  }
  if (step === 5) {
    return "Hold any ASL letter shape for 0.5 seconds";
  }
  return "✅ You're all set! Sign naturally.";
}

export default function LiveTutorial({
  isOpen,
  step,
  recognitionMode,
  gestureFlashWord,
  currentLetter,
  currentWord,
  holdProgress,
  onStepChange,
  onComplete,
  onDismiss,
}: LiveTutorialProps) {
  useEffect(() => {
    if (!isOpen) {
      return;
    }

    if (step === 1 && recognitionMode === "gesture") {
      onStepChange(2);
    } else if (
      step === 2 &&
      ["GOOD", "BAD"].includes(gestureFlashWord.toUpperCase())
    ) {
      onStepChange(3);
    } else if (step === 3 && gestureFlashWord.toUpperCase() === "I LOVE YOU") {
      onStepChange(4);
    } else if (step === 4 && recognitionMode === "spelling") {
      onStepChange(5);
    } else if (step === 5 && currentWord.length > 0) {
      onStepChange(6);
    }
  }, [
    currentLetter,
    currentWord,
    gestureFlashWord,
    holdProgress,
    isOpen,
    onStepChange,
    recognitionMode,
    step,
  ]);

  useEffect(() => {
    if (!isOpen || step !== 6) {
      return;
    }

    const timeout = window.setTimeout(onComplete, 2000);
    return () => window.clearTimeout(timeout);
  }, [isOpen, onComplete, step]);

  if (!isOpen) {
    return null;
  }

  return (
    <div className="pointer-events-none fixed inset-0 z-[70]">
      {step === 1 || step === 4 ? (
        <div className="absolute right-[max(1rem,calc((100vw-80rem)/2+9rem))] top-20 hidden animate-bounce text-3xl text-[#3B82F6] drop-shadow-2xl md:block">
          ↑
        </div>
      ) : null}

      {step === 2 ? (
        <div className="absolute right-[max(1rem,calc((100vw-80rem)/2+1.5rem))] top-28 hidden h-44 w-32 rounded-[18px] border border-white/10 bg-[#111111]/92 p-3 text-center text-white shadow-2xl md:block">
          <ThumbsUpIcon className="mx-auto h-12 w-12" />
          <p className="text-xs font-semibold">GOOD</p>
          <ThumbsDownIcon className="mx-auto mt-3 h-12 w-12" />
          <p className="text-xs font-semibold">BAD</p>
        </div>
      ) : null}

      {step === 3 ? (
        <div className="absolute right-[max(1rem,calc((100vw-80rem)/2+1.5rem))] top-28 hidden h-28 w-32 rounded-[18px] border border-white/10 bg-[#111111]/92 p-3 text-center text-white shadow-2xl md:block">
          <ILYIcon className="mx-auto h-14 w-14" />
          <p className="text-xs font-semibold">I LOVE YOU</p>
        </div>
      ) : null}

      {step === 5 ? (
        <div className="absolute right-[max(1rem,calc((100vw-80rem)/2+1.5rem))] top-28 hidden w-44 rounded-[18px] border border-white/10 bg-[#111111]/92 p-3 text-white shadow-2xl md:block">
          <p className="text-xs font-semibold">
            Holding {currentLetter || "letter"}: {Math.round(holdProgress * 100)}%
          </p>
          <div className="mt-2 h-2 overflow-hidden rounded-full bg-white/10">
            <div
              className="h-full rounded-full bg-[#3B82F6] transition-all"
              style={{ width: `${Math.round(holdProgress * 100)}%` }}
            />
          </div>
        </div>
      ) : null}

      <div className="pointer-events-auto absolute bottom-4 left-1/2 flex w-[min(92vw,760px)] -translate-x-1/2 items-center justify-between gap-3 rounded-full border border-white/10 bg-[#090909]/92 px-4 py-3 text-sm font-semibold text-white shadow-2xl shadow-black/55 backdrop-blur md:px-5 md:text-base">
        <span className="min-w-0 truncate">{stepBanner(step)}</span>
        <button
          type="button"
          onClick={onDismiss}
          className="shrink-0 rounded-full border border-white/10 bg-white/5 px-3 py-1.5 text-xs font-semibold text-white/70 transition hover:bg-white/10 hover:text-white"
        >
          Hide
        </button>
      </div>
    </div>
  );
}
