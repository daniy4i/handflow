"use client";

import { useEffect, useRef, useState } from "react";
import { Hand, PenLine, Target, X, Zap } from "lucide-react";

import type { RecognitionMode } from "@/src/hooks/useHandFlowPipeline";
import type { SessionAccuracy } from "@/src/workers/handFlowPipeline.types";
import { signalLevelFor, STRONG_SIGNAL_THRESHOLD, TIP_CARD_THRESHOLD } from "@/src/lib/signalQuality";

const STRONG_SIGNAL_FLASH_MS = 2000;
const STRONG_SIGNAL_COOLDOWN_MS = 60_000;

function SignalMeter({ stabilityScore }: { stabilityScore: number | null }) {
  const level = signalLevelFor(stabilityScore);

  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-[4px] border border-[#2a3542] bg-[#141a22] px-3 py-1.5 font-mono text-[10px] font-semibold uppercase tracking-[0.1em]"
      title={
        stabilityScore === null
          ? "Not enough frames yet to measure signal quality"
          : `Stability score: ${Math.round(stabilityScore * 100)}%`
      }
    >
      <span className="text-[#7cc4d8]">Signal:</span>
      <span className="flex items-center gap-[2px]" aria-hidden="true">
        {Array.from({ length: 5 }, (_, index) => (
          <span
            key={index}
            className="h-3 w-1.5 rounded-sm transition-colors"
            style={{
              backgroundColor: index < level.blocks ? level.color : "#2a2a2a",
            }}
          />
        ))}
      </span>
      <span style={{ color: level.blocks > 0 ? level.color : "#666666" }}>{level.label}</span>
    </span>
  );
}

export type SignalQualityProps = {
  recognitionMode: RecognitionMode;
  sessionAccuracy: SessionAccuracy | null;
  totalFrames: number;
  /** How many hands the camera currently sees (0, 1, or 2) — see
   * HandTracker.tsx and routers/translate.py's hand_count field. */
  handCount: number;
};

export default function SignalQuality({
  recognitionMode,
  sessionAccuracy,
  totalFrames,
  handCount,
}: SignalQualityProps) {
  const [tipDismissed, setTipDismissed] = useState(false);
  const [showStrongSignalFlash, setShowStrongSignalFlash] = useState(false);
  const lastFlashAtRef = useRef(0);
  const wasAboveStrongThresholdRef = useRef(false);

  const stabilityScore = sessionAccuracy?.stability_score ?? null;
  const frameCount = sessionAccuracy?.frame_count ?? totalFrames;
  const recommendation = sessionAccuracy?.recommendation ?? null;
  const showTipCard =
    !tipDismissed && stabilityScore !== null && stabilityScore < TIP_CARD_THRESHOLD && Boolean(recommendation);

  // The tip is meant to help right now, not be dismissed forever the first
  // time signal briefly dips -- once stability recovers above the tip
  // threshold, re-arm it so a later dip shows it again instead of staying
  // silently hidden for the rest of the session.
  useEffect(() => {
    if (stabilityScore !== null && stabilityScore >= TIP_CARD_THRESHOLD) {
      setTipDismissed(false);
    }
  }, [stabilityScore]);

  useEffect(() => {
    const isAboveStrongThreshold = stabilityScore !== null && stabilityScore > STRONG_SIGNAL_THRESHOLD;

    // Each session_accuracy report already reflects the last 30 frames
    // (see SessionAccuracyTracker.STABILITY_LOOKBACK), so a report above
    // the threshold already means "30+ consecutive frames were stable" --
    // no separate consecutive-report counter needed. Fire only on the
    // rising edge (not on every report while it stays high), and never
    // more than once per cooldown window.
    if (isAboveStrongThreshold && !wasAboveStrongThresholdRef.current) {
      const now = Date.now();
      if (now - lastFlashAtRef.current > STRONG_SIGNAL_COOLDOWN_MS) {
        lastFlashAtRef.current = now;
        setShowStrongSignalFlash(true);
        const timeout = window.setTimeout(() => {
          setShowStrongSignalFlash(false);
        }, STRONG_SIGNAL_FLASH_MS);
        wasAboveStrongThresholdRef.current = isAboveStrongThreshold;
        return () => window.clearTimeout(timeout);
      }
    }

    wasAboveStrongThresholdRef.current = isAboveStrongThreshold;
  }, [stabilityScore]);

  return (
    <div className="flex flex-col gap-2">
      <div className="flex flex-wrap items-center justify-center gap-2">
        <span
          className={`inline-flex h-8 items-center gap-2 rounded-[4px] border px-3 font-mono text-[10px] font-semibold uppercase tracking-[0.1em] ${
            recognitionMode === "gesture"
              ? "border-[#3B82F6]/40 bg-[#3B82F6]/10 text-blue-100"
              : "border-[#2a3542] bg-[#141a22] text-[#7cc4d8]"
          }`}
        >
          {recognitionMode === "gesture" ? (
            <Hand className="h-3.5 w-3.5" aria-hidden="true" />
          ) : (
            <PenLine className="h-3.5 w-3.5" aria-hidden="true" />
          )}
          {recognitionMode === "gesture" ? "Gesture Mode" : "Spelling Mode"}
        </span>

        <SignalMeter stabilityScore={stabilityScore} />

        <span
          className={`inline-flex h-8 items-center rounded-[4px] border border-[#2a3542] bg-[#141a22] px-3 font-mono text-[10px] font-semibold uppercase tracking-[0.1em] ${
            handCount > 0 ? "text-[#7cc4d8]" : "text-[#666666]"
          }`}
        >
          {handCount === 0 ? "0 hands" : handCount === 1 ? "1 hand" : "2 hands"}
        </span>

        <span className="inline-flex h-8 items-center rounded-[4px] border border-[#2a3542] bg-[#141a22] px-3 font-mono text-[10px] uppercase tracking-[0.1em] text-[#7cc4d8]">
          {frameCount.toLocaleString()} frames
        </span>

        {showStrongSignalFlash && (
          <span className="polish-fade-in inline-flex h-8 items-center gap-1.5 rounded-full border border-[#22C55E]/40 bg-[#22C55E]/15 px-3 text-xs font-semibold text-[#22C55E]">
            <Target className="h-3.5 w-3.5" aria-hidden="true" />
            Strong signal
          </span>
        )}
      </div>

      {showTipCard && (
        <div className="mx-auto flex max-w-md items-center gap-2 rounded-full border border-[#EAB308]/30 bg-[#EAB308]/10 px-4 py-2 text-xs text-yellow-100">
          <Zap className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
          <span className="flex-1">{recommendation}</span>
          <button
            type="button"
            onClick={() => setTipDismissed(true)}
            className="shrink-0 rounded-full p-0.5 text-yellow-100/70 transition hover:bg-white/10 hover:text-yellow-100"
            aria-label="Dismiss tip"
          >
            <X className="h-3.5 w-3.5" aria-hidden="true" />
          </button>
        </div>
      )}
    </div>
  );
}

export type GestureWarningTooltipProps = {
  gestureWarning: string | null;
  onSwitchToGestureMode?: () => void;
};

/**
 * Rendered near the current-letter display in Spelling Mode, not inside
 * the main SignalQuality row above the camera -- separate export so the
 * caller can position it wherever the letter is actually shown.
 */
export function GestureWarningTooltip({
  gestureWarning,
  onSwitchToGestureMode,
}: GestureWarningTooltipProps) {
  const [visible, setVisible] = useState(false);
  const lastWarningRef = useRef<string | null>(null);

  useEffect(() => {
    if (!gestureWarning || gestureWarning === lastWarningRef.current) {
      return;
    }

    lastWarningRef.current = gestureWarning;
    setVisible(true);
    const timeout = window.setTimeout(() => setVisible(false), 3000);
    return () => window.clearTimeout(timeout);
  }, [gestureWarning]);

  if (!visible || !gestureWarning) {
    return null;
  }

  return (
    <div className="polish-fade-in absolute -top-11 left-1/2 z-20 flex -translate-x-1/2 items-center gap-2 whitespace-nowrap rounded-full border border-[#3B82F6]/40 bg-[#111111] px-3 py-1.5 text-xs text-white shadow-xl shadow-black/40 transition-opacity">
      Did you mean{" "}
      <span className="font-semibold text-blue-200">{gestureWarning.toUpperCase()}</span>?
      {onSwitchToGestureMode && (
        <button
          type="button"
          onClick={onSwitchToGestureMode}
          className="rounded-full bg-[#3B82F6]/20 px-2 py-0.5 font-semibold text-blue-100 transition hover:bg-[#3B82F6]/30"
        >
          Switch to Gesture Mode
        </button>
      )}
    </div>
  );
}
