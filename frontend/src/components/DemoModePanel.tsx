"use client";

import { useEffect, useState } from "react";
import {
  ChevronDown,
  Copy,
  FileText,
  Loader2,
  Pause,
  Play,
  RotateCcw,
  Save,
  SkipForward,
  Sparkles,
} from "lucide-react";
import { toast } from "sonner";

import { useAIPolish } from "@/src/hooks/useAIPolish";
import { useDemoPlayback } from "@/src/hooks/useDemoPlayback";
import type { AIProviderConfig } from "@/src/components/AISettings";
import DemoScriptModal from "@/src/components/DemoScriptModal";
import { ILYIcon } from "@/src/components/GestureIcons";
import { estimatedDemoDurationMs, type DemoSpeed } from "@/src/lib/demoTiming";
import type { DemoScriptCategory } from "@/src/lib/demoScripts";

type DemoModePanelProps = {
  providerConfig: AIProviderConfig;
};

const SPEED_OPTIONS: { id: DemoSpeed; label: string }[] = [
  { id: "slow", label: "Slow" },
  { id: "normal", label: "Normal" },
  { id: "fast", label: "Fast" },
];

const CATEGORY_STYLES: Record<DemoScriptCategory, string> = {
  spelling: "border-[#3B82F6]/35 bg-[#3B82F6]/10 text-blue-100",
  gesture: "border-[#A855F7]/35 bg-[#A855F7]/10 text-purple-100",
  mixed: "border-[#22C55E]/35 bg-[#22C55E]/10 text-[#22C55E]",
  "edge case": "border-[#EAB308]/35 bg-[#EAB308]/10 text-yellow-100",
};

function formatEstimatedSeconds(ms: number): string {
  const seconds = Math.max(1, Math.round(ms / 1000));
  return `~${seconds}s`;
}

export default function DemoModePanel({ providerConfig }: DemoModePanelProps) {
  const demo = useDemoPlayback();
  const [isScriptModalOpen, setIsScriptModalOpen] = useState(false);
  const [notesOpen, setNotesOpen] = useState(false);
  const [demoSavedAt, setDemoSavedAt] = useState<Date | null>(null);

  const polishInputText = demo.sentenceTokens
    .map((token) => (token.source === "gesture" ? `🤟 ${token.text}` : token.text))
    .join(" ");

  const {
    polish,
    resetPolish,
    polishedText,
    isPolishing,
    error: polishError,
    providerUsed,
  } = useAIPolish({
    rawText: polishInputText || demo.fullText,
    providerConfig,
  });

  const handleSelectScript = (id: string) => {
    demo.selectScript(id);
    setDemoSavedAt(null);
    resetPolish();
  };

  const handleReset = () => {
    demo.reset();
    setDemoSavedAt(null);
    resetPolish();
  };

  const handleNextPhrase = () => {
    if (!demo.scriptId) {
      return;
    }
    const currentIndex = demo.scripts.findIndex((script) => script.id === demo.scriptId);
    const nextScript = demo.scripts[(currentIndex + 1) % demo.scripts.length];
    handleSelectScript(nextScript.id);
    demo.play();
  };

  const handleRunPolish = () => {
    void polish(polishInputText || demo.fullText);
  };

  // CHANGE 3 — guarantee every demo viewing sees the full product story:
  // signing -> sentence -> AI -> natural English, without anyone needing to
  // remember to click Polish. Guarded by !polishedText/!isPolishing so this
  // only fires once per completed playback (a manual click before the 1.5s
  // elapses sets isPolishing/polishedText first, which cancels this).
  useEffect(() => {
    if (!demo.isComplete || polishedText || isPolishing) {
      return;
    }

    const timeout = window.setTimeout(() => {
      void polish(polishInputText || demo.fullText);
    }, 1500);

    return () => window.clearTimeout(timeout);
  }, [demo.isComplete, polishedText, isPolishing, polish, polishInputText, demo.fullText]);

  const handleSaveDemoTranscript = () => {
    if (!demo.fullText.trim()) {
      toast("Nothing to save yet — play a demo phrase first");
      return;
    }

    // Deliberately does not call the real backend. Demo transcripts are
    // scripted data, not something a real user signed and produced — saving
    // it into a real session history would pollute genuine account data
    // with fake entries. This is a simulated save, clearly labeled as such,
    // even for a presenter who happens to be signed in.
    setDemoSavedAt(new Date());
    toast("Demo transcript \"saved\" (simulated — not written to your account)");
  };

  const handleCopyTranscript = async () => {
    const text = (polishedText || demo.fullText).trim();

    if (!text) {
      toast("Nothing to copy yet — play a demo phrase first");
      return;
    }

    try {
      await navigator.clipboard.writeText(text);
      toast("Transcript copied");
    } catch {
      toast("Couldn't copy — try selecting and copying the text manually");
    }
  };

  return (
    <div className="flex flex-1 flex-col gap-4 p-4 md:p-5">
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-[20px] border border-[#A855F7]/45 bg-[#A855F7]/10 px-4 py-3">
        <div className="flex items-center gap-2 text-sm font-semibold text-purple-100">
          <span aria-hidden="true">🎬</span>
          DEMO MODE — simulated input, not live camera recognition
        </div>
        <button
          type="button"
          onClick={() => setIsScriptModalOpen(true)}
          className="inline-flex h-9 items-center gap-2 rounded-full border border-[#A855F7]/40 bg-[#A855F7]/15 px-3 text-xs font-medium text-purple-100 transition hover:bg-[#A855F7]/25"
        >
          <FileText className="h-3.5 w-3.5" aria-hidden="true" />
          All scripts
        </button>
      </div>

      <div className="-mx-1 flex gap-3 overflow-x-auto px-1 pb-1">
        {demo.scripts.map((script, index) => {
          const isSelected = demo.scriptId === script.id;
          const estimate = formatEstimatedSeconds(estimatedDemoDurationMs(script.words, demo.speed));

          return (
            <button
              key={script.id}
              type="button"
              data-phrase={index}
              onClick={() => handleSelectScript(script.id)}
              className={`w-56 shrink-0 rounded-[18px] border p-3 text-left transition ${
                isSelected
                  ? "border-[#A855F7] bg-[#A855F7]/12 shadow-[0_0_0_1px_rgba(168,85,247,0.3)]"
                  : "border-[#262626] bg-[#090909] hover:border-white/25"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span
                  className={`inline-flex items-center rounded-full border px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${CATEGORY_STYLES[script.category]}`}
                >
                  {script.category}
                </span>
                <span className="text-[10px] text-white/40">{estimate}</span>
              </div>
              <span className="mt-2 block font-mono text-sm text-white">
                {script.displayPhrase}
              </span>
            </button>
          );
        })}
      </div>

      <div className="rounded-[18px] border border-[#262626] bg-[#090909]">
        <button
          type="button"
          onClick={() => setNotesOpen((current) => !current)}
          className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left"
        >
          <span className="text-sm font-semibold text-white/80">
            📋 Presenter notes (not shown to audience)
          </span>
          <ChevronDown
            className={`h-4 w-4 text-white/50 transition-transform ${notesOpen ? "rotate-180" : ""}`}
            aria-hidden="true"
          />
        </button>
        {notesOpen && (
          <div className="border-t border-[#1a1a1a] px-4 py-3">
            {demo.script ? (
              <ul className="space-y-1.5 text-sm leading-6 text-white/70">
                {demo.script.talkingPoints.map((point) => (
                  <li key={point} className="flex gap-2">
                    <span
                      className="mt-2 h-1 w-1 shrink-0 rounded-full bg-[#A855F7]"
                      aria-hidden="true"
                    />
                    {point}
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-sm text-white/45">Pick a phrase above to see its talking points.</p>
            )}
          </div>
        )}
      </div>

      {demo.script ? (
        <>
          <div className="flex flex-wrap items-center gap-3 rounded-[20px] border border-[#262626] bg-[#090909] p-4">
            <button
              type="button"
              data-testid="demo-play"
              onClick={demo.isPlaying ? demo.pause : demo.play}
              className="inline-flex h-10 items-center gap-2 rounded-full bg-[#A855F7] px-4 text-sm font-semibold text-white transition hover:bg-[#9333EA]"
            >
              {demo.isPlaying ? (
                <Pause className="h-4 w-4" aria-hidden="true" />
              ) : (
                <Play className="h-4 w-4" aria-hidden="true" />
              )}
              {demo.isPlaying ? "Pause" : demo.isComplete ? "Replay" : "Play"}
            </button>
            <button
              type="button"
              onClick={handleReset}
              className="inline-flex h-10 items-center gap-2 rounded-full bg-[#141414] px-4 text-sm font-medium text-[#F9FAFB] transition hover:bg-[#1c1c1c]"
            >
              <RotateCcw className="h-4 w-4" aria-hidden="true" />
              Reset demo
            </button>

            <div className="inline-flex items-center rounded-full border border-[#262626] bg-[#141414] p-1">
              {SPEED_OPTIONS.map((option) => (
                <button
                  key={option.id}
                  type="button"
                  data-speed={option.id}
                  onClick={() => demo.setSpeed(option.id)}
                  className={`h-8 rounded-full px-3 text-xs font-medium transition ${
                    demo.speed === option.id
                      ? "bg-[#A855F7] text-white"
                      : "text-white/55 hover:text-white"
                  }`}
                >
                  {option.label}
                </button>
              ))}
            </div>

            <span className="ml-auto text-xs text-white/45">
              {demo.progress.wordsDone}/{demo.progress.wordsTotal} words
            </span>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            {/* LEFT: animated "signing" visualization */}
            <div className="flex flex-col rounded-[24px] border border-[#A855F7]/25 bg-[#141414] p-6">
              <p className="text-xs font-semibold uppercase tracking-wide text-purple-300">
                Signing
              </p>
              <div className="flex flex-1 flex-col items-center justify-center py-6">
                <div className="relative grid h-32 w-32 place-items-center">
                  <svg className="absolute -rotate-90" width="128" height="128" viewBox="0 0 128 128" aria-hidden="true">
                    <circle cx="64" cy="64" r="56" fill="none" stroke="#262626" strokeWidth="8" />
                    <circle
                      cx="64"
                      cy="64"
                      r="56"
                      fill="none"
                      stroke="#A855F7"
                      strokeLinecap="round"
                      strokeWidth="8"
                      strokeDasharray={2 * Math.PI * 56}
                      strokeDashoffset={2 * Math.PI * 56 * (1 - demo.holdProgress)}
                      className="transition-[stroke-dashoffset] duration-75"
                    />
                  </svg>
                  {demo.currentToken?.kind === "gesture" ? (
                    <ILYIcon className="h-16 w-16 letter-scale-in" />
                  ) : (
                    <span
                      key={demo.letterFlash || demo.currentToken?.letter || "idle"}
                      className={`text-5xl font-bold text-white ${
                        demo.letterFlash ? "word-fly-in" : "letter-scale-in"
                      }`}
                    >
                      {demo.letterFlash || demo.currentToken?.letter || "·"}
                    </span>
                  )}
                </div>
                {demo.currentToken?.kind === "gesture" && (
                  <p className="mt-3 text-sm font-medium text-purple-200">
                    {demo.currentToken.text} (whole-word gesture)
                  </p>
                )}
                <p className="mt-4 text-base text-white/75">
                  current word: <span className="font-mono text-white">{demo.currentWord || "—"}</span>
                </p>
              </div>
              <p className="text-center text-xs text-white/35">Simulated • Not your camera</p>
            </div>

            {/* RIGHT: transcript building, same shape as Live Mode */}
            <div className="flex flex-col gap-3">
              <div className="rounded-[18px] border border-[#262626] bg-[#090909] p-4">
                <div className="flex items-center justify-between gap-3">
                  <p className="text-xs font-semibold uppercase tracking-wide text-white/55">
                    Confidence
                  </p>
                  <span className="text-xs font-semibold text-[#22C55E]">
                    {Math.round(demo.currentConfidence * 100)}%
                  </span>
                </div>
                <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-white/10">
                  <div
                    className="h-full bg-[#22C55E] transition-[width] duration-150"
                    style={{ width: `${Math.round(demo.currentConfidence * 100)}%` }}
                  />
                </div>
              </div>

              <div className="min-h-[110px] flex-1 rounded-[20px] border border-[#262626] bg-[#090909] p-4">
                <p className="mb-2 text-xs font-semibold uppercase tracking-wide text-white/55">
                  Sentence (simulated)
                </p>
                <p className="flex flex-wrap items-center gap-1.5 text-lg leading-8 text-white">
                  {demo.sentenceTokens.length ? (
                    demo.sentenceTokens.map((token, index) => (
                      <span
                        key={`${token.text}-${index}`}
                        className={`inline-flex h-6 items-center rounded-full border px-2 text-xs font-semibold ${
                          token.source === "gesture"
                            ? "border-[#3B82F6]/60 bg-[#3B82F6] text-white"
                            : "border-white/80 bg-[#F9FAFB] text-black"
                        }`}
                      >
                        {token.source === "gesture" && <span className="mr-1">🤟</span>}
                        {token.source === "gesture" ? token.text.toLowerCase() : token.text}
                      </span>
                    ))
                  ) : (
                    <span className="text-white/45">—</span>
                  )}
                </p>
                <p className="mt-2 font-mono text-sm text-purple-200">
                  Building: {demo.currentWord || "—"}
                </p>
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <button
              type="button"
              data-testid="run-polish"
              onClick={handleRunPolish}
              disabled={demo.isPlaying || isPolishing || !demo.fullText.trim()}
              className={`inline-flex h-11 items-center gap-2 rounded-full bg-[#3B82F6] px-5 text-sm font-semibold text-white transition hover:bg-[#2563EB] disabled:cursor-not-allowed disabled:opacity-45 ${
                demo.isComplete && !polishedText && !isPolishing ? "animate-pulse" : ""
              }`}
              title="Runs the real AI polish call on the simulated sentence"
            >
              {isPolishing ? (
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              ) : (
                <Sparkles className="h-4 w-4" aria-hidden="true" />
              )}
              {isPolishing ? "Polishing..." : "Run AI Polish"}
            </button>
            <button
              type="button"
              onClick={() => void handleCopyTranscript()}
              className="inline-flex h-11 items-center gap-2 rounded-full bg-[#141414] px-4 text-sm font-medium text-[#F9FAFB] transition hover:bg-[#1c1c1c]"
            >
              <Copy className="h-4 w-4" aria-hidden="true" />
              Copy transcript
            </button>
            <button
              type="button"
              onClick={handleSaveDemoTranscript}
              className="inline-flex h-11 items-center gap-2 rounded-full bg-[#141414] px-4 text-sm font-medium text-[#F9FAFB] transition hover:bg-[#1c1c1c]"
              title="Simulated save — never writes to a real account"
            >
              <Save className="h-4 w-4" aria-hidden="true" />
              Save transcript (demo)
            </button>
          </div>

          {(polishedText || polishError) && (
            <div data-testid="polish-result" className="rounded-[20px] border border-[#A855F7]/30 bg-[#A855F7]/10 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-sm font-semibold text-purple-100">✨ Final polished result</p>
                {providerUsed && (
                  <span className="rounded-full border border-[#A855F7]/40 px-2.5 py-1 text-xs text-purple-100">
                    real AI call via {providerUsed}
                  </span>
                )}
              </div>
              {polishedText ? (
                <>
                  <p className="mt-4 text-[10px] font-semibold uppercase tracking-[0.16em] text-white/35">
                    ── Raw (ASL order) ──
                  </p>
                  <p className="mt-1.5 text-sm text-white/40 line-through decoration-white/25">
                    {demo.fullText}
                  </p>
                  <p className="mt-4 text-[10px] font-semibold uppercase tracking-[0.16em] text-purple-300">
                    ── Polished ──
                  </p>
                  <p className="mt-1.5 text-xl leading-8 text-white">{polishedText}</p>
                </>
              ) : (
                <p className="mt-3 text-sm text-red-200">
                  {polishError} — showing the simulated raw sentence instead.
                </p>
              )}
              <div className="mt-4 flex flex-wrap gap-2">
                <button
                  type="button"
                  onClick={handleNextPhrase}
                  className="inline-flex h-9 items-center gap-2 rounded-full bg-[#A855F7] px-4 text-sm font-semibold text-white transition hover:bg-[#9333EA]"
                >
                  <SkipForward className="h-3.5 w-3.5" aria-hidden="true" />
                  Next phrase
                </button>
                <button
                  type="button"
                  onClick={handleReset}
                  className="inline-flex h-9 items-center gap-2 rounded-full border border-white/10 bg-white/5 px-4 text-sm font-medium text-white/80 transition hover:bg-white/10"
                >
                  <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                  Replay
                </button>
              </div>
            </div>
          )}

          {demoSavedAt && (
            <p className="text-xs text-white/60">
              Demo transcript marked &ldquo;saved&rdquo; locally at{" "}
              {demoSavedAt.toLocaleTimeString()} — this was not written to any account or
              database.
            </p>
          )}
        </>
      ) : (
        <div className="rounded-[20px] border border-dashed border-[#262626] p-10 text-center text-white/45">
          Pick a scripted phrase above to start the simulated demo.
        </div>
      )}

      <DemoScriptModal
        isOpen={isScriptModalOpen}
        onClose={() => setIsScriptModalOpen(false)}
        scripts={demo.scripts}
      />
    </div>
  );
}
