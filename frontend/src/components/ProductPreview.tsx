"use client";

import { useEffect, useState } from "react";
import { Check, Loader2, Sparkles } from "lucide-react";

// Purely a marketing animation for the landing page hero: hardcoded
// strings, no API calls, no real MediaPipe. CSS transitions/keyframes only
// (see globals.css) -- no framer-motion dependency needed for a 5-step loop.
const STEP_DURATION_MS = 2000;
const STEP_COUNT = 5;
const POLISH_SPINNER_MS = 500;

const SENTENCE_WORDS = ["hello", "my", "name", "daniyal"];
const RAW_TEXT = "hello my name daniyal";
const POLISHED_TEXT = "Hello, my name is Daniyal.";

export default function ProductPreview() {
  const [step, setStep] = useState(0);
  const [polishRevealed, setPolishRevealed] = useState(false);

  useEffect(() => {
    const interval = window.setInterval(() => {
      setStep((current) => (current + 1) % STEP_COUNT);
    }, STEP_DURATION_MS);
    return () => window.clearInterval(interval);
  }, []);

  // Step 3 (0-indexed) is "AI Polish": the button-click + spinner show for
  // the first 0.5s, then the before/after result takes over for the rest
  // of that step and stays through step 4's pause before looping.
  useEffect(() => {
    if (step !== 3) {
      setPolishRevealed(false);
      return;
    }

    const timeout = window.setTimeout(() => setPolishRevealed(true), POLISH_SPINNER_MS);
    return () => window.clearTimeout(timeout);
  }, [step]);

  const showSpellingBadge = step === 0 || step === 1;
  const showResult = (step === 3 && polishRevealed) || step === 4;

  return (
    <section className="handflow-surface-strong mx-auto w-full max-w-[420px] overflow-hidden rounded-[30px] p-4 shadow-2xl shadow-black/40">
      <div className="relative aspect-[7/5] overflow-hidden rounded-[24px] bg-black">
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_center,rgba(0,153,255,0.18),transparent_34%),linear-gradient(145deg,#050505,#111)]" />

        {showSpellingBadge && (
          <div className="absolute left-3 top-3 rounded-full bg-[#3B82F6]/90 px-3 py-1 text-xs font-semibold text-white">
            ✍️ Spelling Mode
          </div>
        )}

        {step === 0 && (
          <>
            <div className="absolute left-[10%] top-[18%] h-[64%] w-[40%] animate-pulse rounded-full border border-white/12" />
            <svg
              className="absolute inset-0 h-full w-full text-white/80"
              viewBox="0 0 640 400"
              aria-hidden="true"
            >
              <path
                d="M150 285 L189 224 L232 250 L274 190 L322 220"
                fill="none"
                stroke="#ffffff"
                strokeLinecap="round"
                strokeWidth="5"
              />
              {[150, 189, 232, 274, 322, 214, 258, 300].map((x, index) => (
                <circle
                  key={`${x}-${index}`}
                  cx={x}
                  cy={[285, 224, 250, 190, 220, 308, 286, 300][index]}
                  r="8"
                  fill={index % 2 ? "#0099ff" : "#ffffff"}
                />
              ))}
            </svg>
          </>
        )}

        {step === 0 && (
          <div
            key="letter-h"
            className="letter-scale-in absolute bottom-16 right-8 text-7xl font-bold text-white"
          >
            H
          </div>
        )}

        {step === 1 && (
          <div
            key="word-builds"
            className="polish-fade-in absolute inset-0 flex flex-col items-center justify-center gap-3"
          >
            <p className="flex text-5xl font-bold tracking-wide text-white">
              {"HELLO".split("").map((letter, index) => (
                <span
                  key={index}
                  className="letter-scale-in inline-block"
                  style={{ animationDelay: `${index * 90}ms`, animationFillMode: "backwards" }}
                >
                  {letter}
                </span>
              ))}
            </p>
            <p className="font-mono text-sm text-[#22C55E]">Building: H E L L O</p>
          </div>
        )}

        {(step === 0 || step === 1) && (
          <div className="absolute inset-x-5 bottom-5">
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-white/10">
              <div
                className="h-full bg-[#3B82F6] transition-[width] duration-500 ease-out"
                style={{ width: step === 0 ? "60%" : "100%" }}
              />
            </div>
          </div>
        )}

        {step === 2 && (
          <div
            key="sentence-grows"
            className="absolute inset-0 flex flex-wrap items-center justify-center gap-2 px-8"
          >
            {SENTENCE_WORDS.map((word, index) => (
              <span
                key={word}
                className="word-chip-slide rounded-full border border-white/80 bg-[#F9FAFB] px-3 py-1.5 text-sm font-semibold text-black"
                style={{ animationDelay: `${index * 180}ms`, animationFillMode: "backwards" }}
              >
                {word}
              </span>
            ))}
          </div>
        )}

        {step === 3 && !polishRevealed && (
          <div
            key="polish-clicking"
            className="polish-fade-in absolute inset-0 flex flex-col items-center justify-center gap-3"
          >
            <span className="handflow-auto-press inline-flex items-center gap-2 rounded-full bg-[#3B82F6] px-5 py-2.5 text-sm font-semibold text-white shadow-[0_0_24px_rgba(59,130,246,0.35)]">
              <Sparkles className="h-4 w-4" aria-hidden="true" />
              Polish
            </span>
            <p className="flex items-center gap-2 text-xs text-white/50">
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
              Polishing...
            </p>
          </div>
        )}

        {showResult && (
          <div
            key="polish-result"
            className="polish-fade-in absolute inset-0 flex flex-col items-center justify-center gap-3 px-6 text-center"
          >
            <p className="text-xs text-white/40 line-through decoration-white/25">{RAW_TEXT}</p>
            <p className="text-xl font-semibold leading-7 text-white">{POLISHED_TEXT}</p>
            <span className="letter-scale-in grid h-8 w-8 place-items-center rounded-full bg-[#22C55E]/15">
              <Check className="h-4 w-4 text-[#22C55E]" aria-hidden="true" />
            </span>
          </div>
        )}
      </div>
    </section>
  );
}
