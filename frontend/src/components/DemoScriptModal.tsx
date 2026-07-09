"use client";

import { useRef } from "react";
import { X } from "lucide-react";

import { useCloseOnEscape } from "@/src/hooks/useCloseOnEscape";
import { useFocusTrap } from "@/src/hooks/useFocusTrap";
import type { DemoScript } from "@/src/lib/demoScripts";

type DemoScriptModalProps = {
  isOpen: boolean;
  onClose: () => void;
  scripts: DemoScript[];
};

export default function DemoScriptModal({ isOpen, onClose, scripts }: DemoScriptModalProps) {
  const panelRef = useRef<HTMLElement | null>(null);
  useCloseOnEscape(isOpen, onClose);
  useFocusTrap(isOpen, panelRef);

  return (
    <>
      <div
        className={`fixed inset-0 z-50 bg-black/70 transition-opacity duration-300 ${
          isOpen ? "opacity-100" : "pointer-events-none opacity-0"
        }`}
        onClick={onClose}
      />

      <section
        ref={panelRef}
        tabIndex={-1}
        className={`fixed inset-x-0 bottom-0 z-50 flex max-h-[85dvh] w-full flex-col overflow-hidden rounded-t-[30px] border-t border-[#262626] bg-[#141414] text-white shadow-2xl shadow-black/60 transition-transform duration-300 md:inset-x-auto md:right-6 md:top-1/2 md:bottom-auto md:max-h-[80dvh] md:w-full md:max-w-lg md:-translate-y-1/2 md:rounded-[24px] md:border ${
          isOpen
            ? "translate-y-0 md:translate-y-[-50%]"
            : "translate-y-full md:translate-y-[-40%] md:opacity-0"
        }`}
        aria-label="Demo script and talking points"
      >
        <header className="flex items-center justify-between border-b border-[#262626] px-5 py-4">
          <div>
            <p className="text-lg font-semibold">Demo script</p>
            <p className="text-sm text-white/50">
              Suggested narration for each scripted phrase — for the presenter, not the audience.
            </p>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="grid h-9 w-9 shrink-0 place-items-center rounded-full bg-[#1c1c1c] text-white/75 transition hover:text-white"
            aria-label="Close demo script"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </header>

        <div className="flex-1 space-y-4 overflow-y-auto px-5 py-5">
          <div className="rounded-[16px] border border-[#A855F7]/30 bg-[#A855F7]/10 p-3 text-sm leading-6 text-purple-100">
            Everything below happens in Demo Mode: scripted input, not the live camera. Say so out
            loud when you switch into it — the goal is a smooth demo, not a misleading one.
          </div>

          {scripts.map((script, index) => (
            <article key={script.id} className="rounded-[18px] border border-[#262626] bg-[#090909] p-4">
              <p className="text-xs font-semibold uppercase tracking-wide text-white/55">
                {index + 1}. {script.label}
              </p>
              <p className="mt-1 font-mono text-sm text-white">{script.displayPhrase}</p>
              <ul className="mt-3 space-y-1.5 text-sm leading-6 text-white/70">
                {script.talkingPoints.map((point) => (
                  <li key={point} className="flex gap-2">
                    <span className="mt-2 h-1 w-1 shrink-0 rounded-full bg-[#A855F7]" aria-hidden="true" />
                    {point}
                  </li>
                ))}
              </ul>
            </article>
          ))}
        </div>
      </section>
    </>
  );
}
