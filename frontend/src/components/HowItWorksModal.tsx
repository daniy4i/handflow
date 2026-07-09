"use client";

import { useRef, useState } from "react";
import { Brain, Code2, Cpu, Eye, FileText, HelpCircle, Server, Sparkles, X } from "lucide-react";

import { useCloseOnEscape } from "@/src/hooks/useCloseOnEscape";
import { useFocusTrap } from "@/src/hooks/useFocusTrap";

type HowItWorksModalProps = {
  buttonClassName?: string;
};

const sections = [
  {
    icon: Eye,
    emoji: "👁️",
    title: "Hand Detection",
    body: "MediaPipe Hands extracts 21 3D landmarks from your hand at 30fps directly in your browser. No video is ever uploaded.",
  },
  {
    icon: Brain,
    emoji: "🧠",
    title: "Sign Classification",
    body: "HandFlowNet, a 4-layer neural network trained on ASL fingerspelling images, classifies your hand pose into one of 28 signs (26 letters plus space and delete) — check the live metrics panel for your actual inference time.",
  },
  {
    icon: FileText,
    emoji: "📝",
    title: "Word Building",
    body: "A letter is confirmed once you hold it steadily for under a second, which adds it to the current word. A space gesture finalizes each word into your sentence.",
  },
  {
    icon: Sparkles,
    emoji: "✨",
    title: "AI Polish",
    body: "Your raw signed sentence is sent to your chosen AI provider — Groq, Gemini, Anthropic, or a local Ollama model — to produce natural English.",
  },
];

const stack = [
  { name: "Next.js", icon: Code2 },
  { name: "FastAPI", icon: Server },
  { name: "PyTorch", icon: Brain },
  { name: "MediaPipe", icon: Eye },
  { name: "Groq", icon: Cpu },
  { name: "Ollama", icon: Cpu },
  { name: "Docker", icon: Server },
];

export default function HowItWorksModal({ buttonClassName }: HowItWorksModalProps = {}) {
  const [isOpen, setIsOpen] = useState(false);
  const panelRef = useRef<HTMLElement | null>(null);
  useCloseOnEscape(isOpen, () => setIsOpen(false));
  useFocusTrap(isOpen, panelRef);

  return (
    <>
      <button
        type="button"
        onClick={() => setIsOpen(true)}
        className={
          buttonClassName ??
          "inline-flex h-11 items-center gap-2 rounded-full bg-[#141414] px-3 text-sm font-medium text-[#F9FAFB] transition hover:bg-[#1c1c1c]"
        }
        aria-label="Open how HANDFLOW works"
      >
        <HelpCircle className="h-4 w-4" aria-hidden="true" />
        <span className="hidden lg:inline">How it works</span>
      </button>

      <div
        className={`fixed inset-0 z-50 grid place-items-center bg-black/70 px-4 transition-opacity duration-300 ${
          isOpen ? "opacity-100" : "pointer-events-none opacity-0"
        }`}
        onClick={() => setIsOpen(false)}
      >
        <section
          ref={panelRef}
          tabIndex={-1}
          className={`max-h-[90vh] w-full max-w-3xl overflow-y-auto rounded-[30px] border border-[#262626] bg-[#141414] text-[#F9FAFB] shadow-2xl shadow-black/60 transition duration-300 ${
            isOpen ? "scale-100 opacity-100" : "scale-95 opacity-0"
          }`}
          onClick={(event) => event.stopPropagation()}
        >
          <header className="flex items-center justify-between border-b border-[#262626] px-5 py-4">
            <div>
              <p className="text-2xl font-semibold tracking-normal">How HANDFLOW Works</p>
              <p className="mt-1 text-sm text-[#999999]">Browser vision, local inference, AI polish.</p>
            </div>
            <button
              type="button"
              onClick={() => setIsOpen(false)}
              className="grid h-9 w-9 place-items-center rounded-full bg-[#1c1c1c] text-white/75 transition hover:text-white"
              aria-label="Close how it works"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </header>

          <div className="grid gap-3 p-5 md:grid-cols-2">
            {sections.map((section) => {
              const Icon = section.icon;

              return (
                <article key={section.title} className="rounded-[22px] border border-[#262626] bg-[#090909] p-4">
                  <div className="flex items-center gap-3">
                    <span className="text-2xl" aria-hidden="true">
                      {section.emoji}
                    </span>
                    <Icon className="h-5 w-5 text-[#0099ff]" aria-hidden="true" />
                    <h2 className="font-semibold">{section.title}</h2>
                  </div>
                  <p className="mt-3 text-sm leading-6 text-[#cfcfcf]">{section.body}</p>
                </article>
              );
            })}
          </div>

          <footer className="border-t border-[#262626] px-5 py-4">
            <div className="flex flex-wrap gap-2">
              {stack.map((item) => {
                const Icon = item.icon;

                return (
                  <span
                    key={item.name}
                    className="inline-flex items-center gap-2 rounded-full bg-[#090909] px-3 py-1.5 text-xs text-[#D1D5DB]"
                  >
                    <Icon className="h-3.5 w-3.5 text-[#0099ff]" aria-hidden="true" />
                    {item.name}
                  </span>
                );
              })}
            </div>
          </footer>
        </section>
      </div>
    </>
  );
}
