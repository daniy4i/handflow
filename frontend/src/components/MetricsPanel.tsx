"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import { Activity, X } from "lucide-react";

import { useCloseOnEscape } from "@/src/hooks/useCloseOnEscape";
import { useFocusTrap } from "@/src/hooks/useFocusTrap";

type MetricsPanelProps = {
  inferenceMs: number;
  wsLatencyMs: number;
  fps: number;
  totalFrames: number;
  letterCount: number;
  wordCount: number;
  sessionActive: boolean;
  provider: string;
  model: string;
  buttonClassName?: string;
};

function formatDuration(seconds: number) {
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const remainingSeconds = seconds % 60;

  return [hours, minutes, remainingSeconds]
    .map((value) => value.toString().padStart(2, "0"))
    .join(":");
}

function MetricRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline justify-between gap-4 py-1.5 text-sm">
      <span className="text-white/50">{label}</span>
      <span className="font-medium text-[#F9FAFB]">{value}</span>
    </div>
  );
}

function MetricGroup({ title, children }: { title: string; children: ReactNode }) {
  return (
    <div>
      <p className="text-[11px] font-semibold uppercase tracking-wide text-white/55">{title}</p>
      <div className="mt-1 divide-y divide-white/5">{children}</div>
    </div>
  );
}

export default function MetricsPanel({
  inferenceMs,
  wsLatencyMs,
  fps,
  totalFrames,
  letterCount,
  wordCount,
  sessionActive,
  provider,
  model,
  buttonClassName,
}: MetricsPanelProps) {
  const [isOpen, setIsOpen] = useState(false);
  const panelRef = useRef<HTMLDivElement | null>(null);
  useCloseOnEscape(isOpen, () => setIsOpen(false));
  useFocusTrap(isOpen, panelRef);
  const [sessionSeconds, setSessionSeconds] = useState(0);
  const [averageInferenceMs, setAverageInferenceMs] = useState(0);
  const sessionStartRef = useRef<number | null>(null);
  const inferenceSamplesRef = useRef<number[]>([]);

  useEffect(() => {
    if (inferenceMs <= 0) {
      return;
    }

    const samples = inferenceSamplesRef.current;
    samples.push(inferenceMs);

    while (samples.length > 30) {
      samples.shift();
    }

    setAverageInferenceMs(
      samples.reduce((sum, value) => sum + value, 0) / samples.length,
    );
  }, [inferenceMs]);

  useEffect(() => {
    if (sessionActive && sessionStartRef.current === null) {
      sessionStartRef.current = Date.now();
    }
  }, [sessionActive]);

  useEffect(() => {
    const timer = window.setInterval(() => {
      if (sessionStartRef.current === null) {
        setSessionSeconds(0);
        return;
      }

      setSessionSeconds(Math.floor((Date.now() - sessionStartRef.current) / 1000));
    }, 1000);

    return () => window.clearInterval(timer);
  }, []);

  return (
    <>
      <button
        type="button"
        onClick={() => setIsOpen((current) => !current)}
        className={
          buttonClassName ??
          "inline-flex h-11 items-center gap-2 rounded-full bg-[#141414] px-3 text-sm font-medium text-[#F9FAFB] transition hover:bg-[#1c1c1c]"
        }
        aria-label="Toggle session metrics panel"
        aria-expanded={isOpen}
      >
        <Activity className="h-4 w-4" aria-hidden="true" />
        <span className="hidden sm:inline">Metrics</span>
      </button>

      <div
        className={`fixed inset-0 z-40 bg-black/45 transition-opacity duration-300 ${
          isOpen ? "opacity-100" : "pointer-events-none opacity-0"
        }`}
        onClick={() => setIsOpen(false)}
      />

      {isOpen && (
        <div
          ref={panelRef}
          tabIndex={-1}
          className="fixed inset-x-3 bottom-3 z-50 max-h-[82vh] overflow-y-auto rounded-[24px] border border-[#262626] bg-[#141414] p-5 shadow-2xl shadow-black/50 md:inset-x-auto md:bottom-20 md:left-6 md:w-[22rem]"
          role="dialog"
          aria-label="Session metrics"
        >
          <div className="flex items-start justify-between gap-3">
            <div>
              <p className="text-base font-semibold text-[#F9FAFB]">Session metrics</p>
              <p className="mt-0.5 text-xs text-white/60">
                Technical detail for debugging — not required for normal use.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setIsOpen(false)}
              className="grid h-8 w-8 shrink-0 place-items-center rounded-full bg-[#1c1c1c] text-white/70 transition hover:text-white"
              aria-label="Close session metrics"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>

          <div className="mt-4 space-y-4">
            <MetricGroup title="Recognition speed">
              <MetricRow label="Avg. inference time" value={`${averageInferenceMs.toFixed(0)} ms`} />
              <MetricRow label="Connection latency" value={`${wsLatencyMs.toFixed(0)} ms`} />
              <MetricRow label="Camera frame rate" value={`${fps.toFixed(0)} fps`} />
            </MetricGroup>

            <MetricGroup title="This session">
              <MetricRow label="Duration" value={formatDuration(sessionSeconds)} />
              <MetricRow label="Frames processed" value={totalFrames.toLocaleString()} />
              <MetricRow label="Letters confirmed" value={letterCount.toLocaleString()} />
              <MetricRow label="Words built" value={wordCount.toLocaleString()} />
            </MetricGroup>

            <MetricGroup title="AI polish">
              <MetricRow label="Provider" value={provider} />
              <MetricRow label="Model" value={model} />
            </MetricGroup>
          </div>
        </div>
      )}
    </>
  );
}
