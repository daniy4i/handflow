"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { Volume2, VolumeX, X } from "lucide-react";

import GestureStickers from "./GestureStickers";
import HandLandmarkMap from "./HandLandmarkMap";
import {
  ACTS,
  GRAMMAR_RULES,
  MARQUEE_ITEMS,
  PIPELINE_STAGES,
  RECOGNITION_SPECS,
  RECONSTRUCTIONS,
  STACK_ENTRIES,
  VOID_TINT,
  getAct,
  type ActConfig,
  type ActKey,
} from "./labsData";

type Phase = "boot" | "grid" | "act";

// ── Small shared pieces ─────────────────────────────────────────────────────

function CornerReticle({ x, y, accent }: { x: number; y: number; accent: string }) {
  return (
    <svg
      className="pointer-events-none absolute z-20 -translate-x-1/2 -translate-y-1/2"
      style={{ left: x, top: y }}
      width="30"
      height="30"
      viewBox="0 0 30 30"
      aria-hidden="true"
    >
      {[
        "M2 8 L2 2 L8 2",
        "M22 2 L28 2 L28 8",
        "M28 22 L28 28 L22 28",
        "M8 28 L2 28 L2 22",
      ].map((d) => (
        <path key={d} d={d} fill="none" stroke={accent} strokeWidth="1.6" />
      ))}
    </svg>
  );
}

function ActCard({
  act,
  onOpen,
}: {
  act: ActConfig;
  onOpen: (key: ActKey) => void;
}) {
  const [reticle, setReticle] = useState<{ x: number; y: number } | null>(null);

  return (
    <button
      type="button"
      onClick={() => onOpen(act.key)}
      onMouseMove={(event) => {
        const rect = event.currentTarget.getBoundingClientRect();
        setReticle({ x: event.clientX - rect.left, y: event.clientY - rect.top });
      }}
      onMouseLeave={() => setReticle(null)}
      className="group relative flex h-[360px] flex-col justify-between overflow-hidden rounded-[3px] border p-5 text-left transition-colors duration-200 sm:h-[420px] lg:h-[460px]"
      style={{ borderColor: `${act.accent}44`, backgroundColor: "rgba(19,25,32,0.55)" }}
    >
      {/* accent fill on hover */}
      <span
        className="labs-topo pointer-events-none absolute inset-0 opacity-0 transition-opacity duration-200 group-hover:opacity-100"
        style={{ backgroundColor: act.accent }}
        aria-hidden="true"
      />
      <span
        className="labs-mono relative z-10 text-[11px] transition-colors group-hover:text-black"
        style={{ color: act.accent }}
      >
        {act.code}
      </span>
      <span className="relative z-10">
        <span className="block text-4xl font-light tracking-tight text-white transition-colors group-hover:text-black">
          {act.label}
        </span>
        <span className="mt-1.5 block text-xs text-[var(--labs-muted)] transition-colors group-hover:text-black/70">
          {act.tagline}
        </span>
      </span>
      {/* underline accent bar */}
      <span
        className="absolute inset-x-0 bottom-0 h-[2px]"
        style={{ backgroundColor: act.accent }}
        aria-hidden="true"
      />
      {reticle && <CornerReticle x={reticle.x} y={reticle.y} accent="#000000" />}
    </button>
  );
}

function SectionLabel({ children, accent }: { children: React.ReactNode; accent?: string }) {
  return (
    <span
      className="labs-mono text-[10px]"
      style={{ color: accent ?? "var(--labs-label)" }}
    >
      {children}
    </span>
  );
}

// ── Acts ────────────────────────────────────────────────────────────────────

function RecognitionAct({ act }: { act: ActConfig }) {
  return (
    <div className="grid gap-8 lg:grid-cols-[1fr_0.9fr]">
      <div>
        <SectionLabel>{act.code}</SectionLabel>
        <h2 className="labs-display mt-3 text-5xl text-white">Hands in, English out.</h2>
        <p className="mt-4 max-w-md text-sm leading-6 text-[var(--labs-muted)]">
          MediaPipe extracts 21 hand landmarks from your webcam entirely in the browser. Only
          those coordinates are ever sent — never video, never images. From there a PyTorch
          classifier and a geometric gesture engine run on every single frame.
        </p>

        <div className="mt-6 space-y-2">
          {PIPELINE_STAGES.map((stage, index) => {
            const isActive = index === 0;
            return (
              <div
                key={stage.code}
                className="flex items-center gap-3 rounded-[8px] border px-3 py-2.5"
                style={
                  isActive
                    ? { backgroundColor: act.accent, borderColor: act.accent }
                    : { borderColor: "var(--labs-line)", backgroundColor: "transparent" }
                }
              >
                <span
                  className="grid h-4 w-4 shrink-0 place-items-center border text-[8px]"
                  style={{
                    borderColor: isActive ? "#000" : act.accent,
                    color: isActive ? "#000" : act.accent,
                  }}
                >
                  {isActive ? "✓" : ""}
                </span>
                <span
                  className={`labs-mono text-[11px] ${isActive ? "text-black" : "text-white"}`}
                >
                  {`{${stage.code}} ${stage.name}`}
                </span>
                <span
                  className={`ml-auto hidden text-[11px] sm:block ${
                    isActive ? "text-black/70" : "text-[var(--labs-muted)]"
                  }`}
                >
                  {stage.detail}
                </span>
              </div>
            );
          })}
        </div>

        <Link
          href="/privacy"
          className="labs-mono mt-5 inline-block border-b pb-0.5 text-[10px] text-[var(--labs-label)] transition-colors hover:text-white"
          style={{ borderColor: "var(--labs-line)" }}
        >
          Privacy &amp; data handling →
        </Link>
      </div>

      <div className="relative">
        <SectionLabel>Landmark Map</SectionLabel>
        <div className="relative mt-3">
          <HandLandmarkMap accent={act.accent} />
          {/* pinned "spec sheet" document */}
          <div className="absolute -bottom-4 -right-3 w-40 rotate-[-6deg] rounded-[8px] border border-[var(--labs-line)] bg-[#0e0f13] shadow-2xl shadow-black/50">
            <div className="labs-hazard h-2 w-full rounded-t-[8px]" aria-hidden="true" />
            <div className="p-3">
              <span className="labs-mono text-[8px] text-[var(--labs-muted)]">Signal Spec</span>
              <div className="mt-2 grid grid-cols-2 gap-y-1.5">
                {RECOGNITION_SPECS.map((spec) => (
                  <div key={spec.label}>
                    <div className="labs-mono text-[7px] text-[var(--labs-muted)]">
                      {spec.label}
                    </div>
                    <div
                      className="labs-display text-base leading-none"
                      style={{ color: act.accent }}
                    >
                      {spec.value}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function GrammarAct({ act }: { act: ActConfig }) {
  const [reconIndex, setReconIndex] = useState(0);

  useEffect(() => {
    const interval = window.setInterval(() => {
      setReconIndex((current) => (current + 1) % RECONSTRUCTIONS.length);
    }, 3400);
    return () => window.clearInterval(interval);
  }, []);

  const recon = RECONSTRUCTIONS[reconIndex];

  return (
    <div className="grid gap-8 lg:grid-cols-[1fr_0.9fr]">
      <div>
        <SectionLabel>{act.code}</SectionLabel>
        <h2 className="labs-display mt-3 text-5xl text-white">ASL → English.</h2>
        <p className="mt-4 max-w-md text-sm leading-6 text-[var(--labs-muted)]">
          Signs don&apos;t arrive in English word order. A grammar engine plus a fast LLM
          reconstruct raw ASL-order text into natural English — adding the tense, articles, and
          structure that ASL simply doesn&apos;t encode, while staying honest about what was
          actually signed.
        </p>

        <div className="mt-6 grid grid-cols-1 gap-2 sm:grid-cols-2">
          {GRAMMAR_RULES.map((rule) => (
            <div
              key={rule.code}
              className="rounded-[8px] border border-[var(--labs-line)] px-3 py-2"
            >
              <span className="labs-mono text-[10px]" style={{ color: act.accent }}>
                {`{${rule.code}} ${rule.name}`}
              </span>
              <p className="mt-1 text-[11px] leading-4 text-[var(--labs-muted)]">{rule.detail}</p>
            </div>
          ))}
        </div>
      </div>

      <div>
        <SectionLabel>Reconstruction Log</SectionLabel>
        <div className="mt-3 rounded-[16px] border border-[var(--labs-line)] bg-[#0b0910] p-5">
          <div className="labs-mono mb-4 flex items-center justify-between text-[9px] text-[var(--labs-muted)]">
            <span>LIVE TRANSFORM</span>
            <span style={{ color: act.accent }}>
              {String(reconIndex + 1).padStart(2, "0")}/
              {String(RECONSTRUCTIONS.length).padStart(2, "0")}
            </span>
          </div>

          <div key={reconIndex} className="labs-act-enter space-y-4">
            <div>
              <span className="labs-mono text-[8px] text-[var(--labs-muted)]">RAW · ASL ORDER</span>
              <p className="mt-1 font-mono text-sm text-white/40 line-through decoration-white/20">
                {recon.raw}
              </p>
            </div>
            <div className="flex justify-center">
              <span style={{ color: act.accent }}>↓</span>
            </div>
            <div>
              <span className="labs-mono text-[8px]" style={{ color: act.accent }}>
                POLISHED · ENGLISH
              </span>
              <p className="mt-1 text-xl leading-7 text-white">{recon.polished}</p>
            </div>
          </div>

          <div className="mt-5 flex items-center gap-2 border-t border-[var(--labs-line)] pt-3">
            <span className="labs-mono text-[8px] text-[var(--labs-muted)]">PROVIDERS</span>
            <span className="labs-mono text-[8px] text-white">
              GROQ · GEMINI · ANTHROPIC · OLLAMA
            </span>
          </div>
        </div>
      </div>
    </div>
  );
}

function GesturesAct({ act }: { act: ActConfig }) {
  return (
    <div className="grid gap-8 lg:grid-cols-[1fr_0.9fr]">
      <div>
        <SectionLabel>{act.code}</SectionLabel>
        <h2 className="labs-display mt-3 text-5xl text-white">The handshapes.</h2>
        <p className="mt-4 max-w-md text-sm leading-6 text-[var(--labs-muted)]">
          Gesture Mode recognizes a small, deliberate set of whole-word signs — held for about a
          second, no spelling required. It&apos;s intentionally limited to static, single-frame
          handshapes: the original reliable word gestures, ASL number proxies, and NO&apos;s tap
          endpoint — not a shaky promise of everything.
        </p>
        <div className="mt-6 flex flex-wrap gap-2">
          {["GOOD", "BAD", "STOP / HELLO", "ILY", "YES", "OKAY", "0-10", "NO"].map((name) => (
            <span
              key={name}
              className="labs-mono rounded-full border px-3 py-1.5 text-[10px] text-white"
              style={{ borderColor: `${act.accent}66` }}
            >
              {name}
            </span>
          ))}
        </div>
        <p className="mt-6 max-w-md text-xs leading-5 text-[var(--labs-muted)]">
          Try it: grab and drag the stickers. In the live app, holding any of these handshapes to
          the camera drops the whole word straight into your sentence.
        </p>
      </div>

      <div>
        <SectionLabel accent={act.accent}>Drag Layer</SectionLabel>
        <div className="mt-3">
          <GestureStickers accent={act.accent} />
        </div>
      </div>
    </div>
  );
}

function StackAct({ act }: { act: ActConfig }) {
  const core = STACK_ENTRIES.filter((entry) => entry.tier === "core");
  const support = STACK_ENTRIES.filter((entry) => entry.tier === "support");

  return (
    <div>
      <SectionLabel>{act.code}</SectionLabel>
      <h2 className="labs-display mt-3 text-5xl text-white">Built with.</h2>
      <p className="mt-4 max-w-xl text-sm leading-6 text-[var(--labs-muted)]">
        A real ML pipeline, a real product UX, and an honest approach to uncertainty — assembled
        from tools that do one thing well.
      </p>

      <div className="mt-6 grid gap-3 md:grid-cols-3">
        {core.map((entry) => (
          <div
            key={entry.name}
            className="flex flex-col rounded-[10px] border p-4"
            style={{ borderColor: `${act.accent}55`, backgroundColor: "#14130d" }}
          >
            <div className="labs-mono flex items-center gap-1.5 text-[9px]" style={{ color: act.accent }}>
              <span aria-hidden="true">◈</span> CORE STACK
            </div>
            <div className="labs-display mt-3 text-2xl text-white">{entry.name}</div>
            <p className="mt-2 flex-1 text-[11px] leading-4 text-[var(--labs-muted)]">
              {entry.blurb}
            </p>
            <a
              href={entry.url}
              target="_blank"
              rel="noreferrer"
              className="labs-mono mt-4 inline-block self-start rounded-full border px-3 py-1.5 text-[9px] text-white transition-colors hover:bg-white/5"
              style={{ borderColor: `${act.accent}66` }}
            >
              Visit site →
            </a>
          </div>
        ))}
      </div>

      <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-4">
        {support.map((entry) => (
          <div
            key={entry.name}
            className="flex items-center justify-between rounded-[10px] border border-[var(--labs-line)] px-4 py-3"
          >
            <span className="labs-display text-lg text-white">{entry.name}</span>
            <a
              href={entry.url}
              target="_blank"
              rel="noreferrer"
              className="labs-mono text-[8px] text-[var(--labs-label)] transition-colors hover:text-white"
            >
              Visit →
            </a>
          </div>
        ))}
      </div>
    </div>
  );
}

function AboutAct({ act }: { act: ActConfig }) {
  return (
    <div>
      <SectionLabel>{act.code}</SectionLabel>
      <h2 className="labs-display mt-3 text-5xl text-white">The builder.</h2>
      <span
        className="labs-mono mt-3 inline-block rounded-[4px] border px-2 py-1 text-[9px]"
        style={{ borderColor: `${act.accent}66`, color: act.accent }}
      >
        DRAFT — AWAITING REAL BIO DETAILS
      </span>

      <p className="mt-4 max-w-xl text-sm leading-6 text-[var(--labs-muted)]">
        [Your name] — [one-line role/identity placeholder].
      </p>

      <div
        className="mt-4 max-w-2xl rounded-[10px] border border-dashed p-4 text-sm leading-6 text-[var(--labs-muted)]"
        style={{ borderColor: `${act.accent}55` }}
      >
        [The real motivation goes here — the honest version of why this exists, not a generic
        mission statement. Raw material already in the repo to start from: CASE_STUDY.md&apos;s
        Resume Bullet Points, LinkedIn Post Draft, and 30-Second Interview Explanation sections
        already describe the accessibility gap this targets and the product-engineering lessons
        learned building it.]
      </div>

      <div className="mt-8">
        <SectionLabel accent={act.accent}>What this demonstrates</SectionLabel>
        <ul className="mt-3 grid gap-3 sm:grid-cols-2">
          {[
            {
              title: "Real-time, on-device hand tracking",
              detail:
                "MediaPipe runs entirely in the browser — only landmark coordinates ever reach the server, never video.",
            },
            {
              title: "A custom-trained classifier",
              detail:
                "HandFlowNet, a from-scratch PyTorch MLP trained on a leak-free, grouped split — not a wrapped third-party API.",
            },
            {
              title: "An LLM reconstruction layer",
              detail:
                "ASL word-order text rebuilt into natural English via a grammar-aware prompt, with Groq/Gemini/Anthropic/local-Ollama fallback.",
            },
            {
              title: "Product engineering around uncertainty",
              detail:
                "Temporal stabilizers, explicit mode boundaries, and honest scope messaging — not just a model demo.",
            },
          ].map((item) => (
            <li
              key={item.title}
              className="rounded-[10px] border p-4"
              style={{ borderColor: `${act.accent}40`, backgroundColor: "var(--labs-panel)" }}
            >
              <div className="labs-display text-base text-white">{item.title}</div>
              <p className="mt-1.5 text-[12px] leading-5 text-[var(--labs-muted)]">{item.detail}</p>
            </li>
          ))}
        </ul>
      </div>

      <div className="mt-8">
        <SectionLabel>Find the builder</SectionLabel>
        <div className="mt-3 flex flex-wrap gap-2">
          {["GitHub", "LinkedIn", "Portfolio"].map((label) => (
            <span
              key={label}
              className="labs-mono rounded-full border border-dashed px-3 py-1.5 text-[9px] text-[var(--labs-muted)]"
              style={{ borderColor: "var(--labs-line)" }}
            >
              {label} — link pending
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}

// ── Root orchestrator ───────────────────────────────────────────────────────

export default function HandFlowLabs() {
  const [phase, setPhase] = useState<Phase>("boot");
  const [activeAct, setActiveAct] = useState<ActKey>("recognition");
  const [bootFilled, setBootFilled] = useState(false);
  const [soundOn, setSoundOn] = useState(false);

  // Web Audio ambient pad, so the sound toggle actually does something without
  // shipping an audio asset. Default OFF: browsers block autoplay and an
  // unprompted drone is hostile — a deliberate, honest deviation from the
  // spec's "sound on at load".
  const audioRef = useRef<{
    ctx: AudioContext;
    gain: GainNode;
    oscillators: OscillatorNode[];
  } | null>(null);

  const stopAudio = useCallback(() => {
    const node = audioRef.current;
    if (!node) {
      return;
    }
    node.gain.gain.cancelScheduledValues(node.ctx.currentTime);
    node.gain.gain.setTargetAtTime(0.0001, node.ctx.currentTime, 0.15);
    window.setTimeout(() => {
      node.oscillators.forEach((osc) => osc.stop());
      void node.ctx.close();
    }, 400);
    audioRef.current = null;
  }, []);

  const toggleSound = useCallback(() => {
    setSoundOn((current) => {
      if (current) {
        stopAudio();
        return false;
      }
      try {
        const AudioCtx =
          window.AudioContext ||
          (window as typeof window & { webkitAudioContext?: typeof AudioContext })
            .webkitAudioContext;
        if (!AudioCtx) {
          return false;
        }
        const ctx = new AudioCtx();
        const gain = ctx.createGain();
        gain.gain.setValueAtTime(0.0001, ctx.currentTime);
        gain.gain.setTargetAtTime(0.014, ctx.currentTime, 0.6);
        const filter = ctx.createBiquadFilter();
        filter.type = "lowpass";
        filter.frequency.value = 480;
        const oscillators = [110, 110.4, 165].map((freq) => {
          const osc = ctx.createOscillator();
          osc.type = "sine";
          osc.frequency.value = freq;
          osc.connect(filter);
          osc.start();
          return osc;
        });
        filter.connect(gain);
        gain.connect(ctx.destination);
        audioRef.current = { ctx, gain, oscillators };
        return true;
      } catch {
        return false;
      }
    });
  }, [stopAudio]);

  useEffect(() => () => stopAudio(), [stopAudio]);

  // Boot sequence: fill the progress bar, then advance to the card grid.
  // Only plays once per browser session — returning within the session skips
  // straight to the grid so the boot never becomes friction on the landing.
  useEffect(() => {
    if (window.sessionStorage.getItem("handflow.labs.booted") === "true") {
      setPhase("grid");
      return;
    }
    const fillTimer = window.setTimeout(() => setBootFilled(true), 120);
    const advanceTimer = window.setTimeout(() => {
      window.sessionStorage.setItem("handflow.labs.booted", "true");
      setPhase("grid");
    }, 2700);
    return () => {
      window.clearTimeout(fillTimer);
      window.clearTimeout(advanceTimer);
    };
  }, []);

  const openAct = useCallback((key: ActKey) => {
    setActiveAct(key);
    setPhase("act");
  }, []);

  const current = getAct(activeAct);
  const rootTint = phase === "act" ? current.tint : VOID_TINT;
  const rootAccent = phase === "act" ? current.accent : "#3B82F6";

  return (
    <div
      className="labs-root"
      style={
        {
          "--labs-tint": rootTint,
          "--labs-accent": rootAccent,
        } as React.CSSProperties
      }
    >
      <div className="labs-scanlines" aria-hidden="true" />

      {phase === "boot" ? (
        <BootScreen filled={bootFilled} />
      ) : (
        <div className="relative z-10 mx-auto flex min-h-dvh w-full max-w-6xl flex-col px-4 py-4 md:px-8">
          <Header soundOn={soundOn} onToggleSound={toggleSound} />

          {phase === "act" && (
            <TabBar activeAct={activeAct} onSelect={openAct} onClose={() => setPhase("grid")} />
          )}

          <main className="flex-1 py-8">
            {phase === "grid" ? (
              <LandingGrid onOpen={openAct} />
            ) : (
              <div key={activeAct} className="labs-act-enter">
                {activeAct === "recognition" && <RecognitionAct act={current} />}
                {activeAct === "grammar" && <GrammarAct act={current} />}
                {activeAct === "gestures" && <GesturesAct act={current} />}
                {activeAct === "stack" && <StackAct act={current} />}
                {activeAct === "about" && <AboutAct act={current} />}
              </div>
            )}
          </main>

          <footer className="labs-mono flex items-center justify-between border-t border-[var(--labs-line)] py-4 text-[9px] text-[var(--labs-muted)]">
            <span>HANDFLOW LABS // CLASSIFIED DOSSIER</span>
            <Link href="/" className="transition-colors hover:text-white">
              ← HANDFLOW.APP
            </Link>
          </footer>
        </div>
      )}
    </div>
  );
}

// ── Chrome (header / tabs / boot / grid) ────────────────────────────────────

function Header({
  soundOn,
  onToggleSound,
}: {
  soundOn: boolean;
  onToggleSound: () => void;
}) {
  return (
    <header className="flex items-center gap-4 border-b border-[var(--labs-line)] pb-3">
      <div className="flex shrink-0 items-center gap-2.5">
        <span
          aria-hidden="true"
          className="grid h-8 w-8 place-items-center rounded-[6px] text-sm font-black text-white"
          style={{
            backgroundImage:
              "radial-gradient(circle at 3px 3px, rgba(255,255,255,0.5) 1px, transparent 1.4px), linear-gradient(135deg, #ff7a3d, #d44df0 55%, #3b82f6)",
            backgroundSize: "6px 6px, cover",
          }}
        >
          H
        </span>{" "}
        <span
          className="labs-display bg-clip-text text-lg tracking-tight text-transparent"
          style={{ backgroundImage: "linear-gradient(90deg, #ff7a3d, #d44df0 45%, #7fb0c4 82%, #3b82f6)" }}
        >
          HANDFLOW LABS
        </span>
        <span className="align-super text-[8px] text-[var(--labs-muted)]">™</span>
      </div>

      <button
        type="button"
        onClick={onToggleSound}
        className="labs-mono flex shrink-0 items-center gap-1.5 text-[9px] text-[var(--labs-label)] transition-colors hover:text-white"
        aria-pressed={soundOn}
      >
        {soundOn ? <Volume2 className="h-3.5 w-3.5" /> : <VolumeX className="h-3.5 w-3.5" />}
        {soundOn ? "Sound On" : "Sound Off"}
      </button>

      {/* marquee data strip */}
      <div className="ml-auto hidden min-w-0 flex-1 overflow-hidden md:block">
        <div className="labs-marquee-track">
          {Array.from({ length: 2 }).map((_, copy) => (
            <span key={copy} className="flex shrink-0">
              {MARQUEE_ITEMS.map((item) => (
                <span key={item} className="labs-mono px-4 text-[9px] text-[var(--labs-label)]">
                  {item} <span className="text-[var(--labs-muted)]">|</span>
                </span>
              ))}
            </span>
          ))}
        </div>
      </div>
    </header>
  );
}

function TabBar({
  activeAct,
  onSelect,
  onClose,
}: {
  activeAct: ActKey;
  onSelect: (key: ActKey) => void;
  onClose: () => void;
}) {
  return (
    <div className="mt-3 flex items-center gap-1 border-b border-[var(--labs-line)] pb-3">
      {ACTS.map((act) => {
        const isActive = act.key === activeAct;
        return (
          <button
            key={act.key}
            type="button"
            onClick={() => onSelect(act.key)}
            className="labs-mono rounded-[4px] px-2.5 py-1.5 text-[10px] transition-colors sm:px-3"
            style={
              isActive
                ? { backgroundColor: act.accent, color: "#000" }
                : { color: "var(--labs-muted)" }
            }
          >
            {act.label}
          </button>
        );
      })}
      <button
        type="button"
        onClick={onClose}
        aria-label="Close act and return to file index"
        className="ml-auto grid h-6 w-6 place-items-center rounded-[4px] border border-[var(--labs-line)] text-[var(--labs-muted)] transition-colors hover:text-white"
      >
        <X className="h-3.5 w-3.5" />
      </button>
    </div>
  );
}

function BootScreen({ filled }: { filled: boolean }) {
  return (
    <div className="relative z-10 flex min-h-dvh flex-col items-center justify-center px-6">
      <span className="labs-mono text-[11px] text-[var(--labs-label)]">
        Real-time ASL Recognition System
      </span>

      <div
        data-testid="boot-logo-lockup"
        className="mt-6 flex flex-col items-center rounded-[16px] border-2 border-white/80 px-10 py-7"
      >
        <span
          aria-hidden="true"
          className="grid h-12 w-12 place-items-center rounded-[8px] bg-gradient-to-br from-[#ff7a3d] via-[#d44df0] to-[#3b82f6] text-lg font-black text-white"
        >
          H
        </span>{" "}
        <span className="labs-display mt-3 text-3xl leading-none text-white">HANDFLOW</span>{" "}
        <span className="labs-display text-3xl leading-none text-white">
          LABS<span className="align-super text-xs text-[var(--labs-muted)]">™</span>
        </span>
      </div>

      <div
        data-testid="boot-powered-by"
        className="labs-mono mt-6 flex items-center gap-2 text-[9px] text-[var(--labs-muted)]"
      >
        <span className="font-bold text-white">POWERED BY</span>{" "}
        MEDIAPIPE · PYTORCH · GROQ
      </div>

      <div className="mt-6 w-full max-w-sm">
        <div className="relative h-6 overflow-hidden rounded-[4px] border border-[var(--labs-label)]/50">
          <div
            className="labs-boot-fill h-full transition-[width] duration-[2500ms] ease-out"
            style={{ width: filled ? "100%" : "5%" }}
          />
          <span className="labs-mono absolute inset-0 grid place-items-center text-[9px] text-white mix-blend-difference">
            Initializing Pipeline...
          </span>
        </div>
      </div>
    </div>
  );
}

function LandingGrid({ onOpen }: { onOpen: (key: ActKey) => void }) {
  return (
    <div>
      {/* section-start flag bleeding off the left edge */}
      <div
        className="labs-flag mb-6 -ml-4 h-7 w-40 md:-ml-8"
        style={{ backgroundColor: "#3B82F6" }}
        aria-hidden="true"
      />

      {/* ── Hero ── */}
      <div className="mb-10">
        <SectionLabel accent="#3B82F6">000 // Field Report</SectionLabel>
        <h1 className="labs-display mt-3 max-w-3xl text-3xl leading-[1.15] text-white sm:text-4xl">
          In a job interview with no interpreter booked, a Deaf candidate signs to their
          laptop&apos;s webcam — and the interviewer reads back clear, natural English, live,
          with nothing recorded or uploaded.
        </h1>
        <p className="mt-4 max-w-xl text-sm leading-6 text-[var(--labs-muted)]">
          HandFlow reads fingerspelling and a focused set of whole-word signs and numbers, then
          uses AI to reconstruct natural English from ASL word order. It is not a substitute for
          a certified interpreter or a full ASL translation system — we say so on purpose, and
          you&apos;ll see the same disclosure running in the ticker above.
        </p>
        <div className="mt-6 flex flex-wrap items-center gap-3">
          <Link
            href="/translate"
            className="labs-mono rounded-[4px] px-5 py-2.5 text-[11px] font-bold text-black transition-opacity hover:opacity-90"
            style={{ backgroundColor: "#3B82F6" }}
          >
            Launch HandFlow — Free, No Account Needed →
          </Link>
          <span className="labs-mono text-[10px] text-[var(--labs-muted)]">
            Sign in only if you want to save session history
          </span>
        </div>
      </div>

      {/* ── Flagship scenario ── */}
      <div
        className="labs-topo mb-10 rounded-[10px] border p-5 sm:p-6"
        style={{ borderColor: "var(--labs-line)", backgroundColor: "var(--labs-panel)" }}
      >
        <SectionLabel accent="#22C55E">001 // Case File — The Interview</SectionLabel>
        <p className="mt-3 max-w-2xl text-[15px] leading-7 text-[var(--labs-text)]">
          Priya has a second-round interview for a data analyst role. Scheduling fell through and
          no interpreter is available — that&apos;s not going to decide whether she gets the job.
        </p>
        <p className="mt-3 max-w-2xl text-[15px] leading-7 text-[var(--labs-text)]">
          She opens HandFlow on her laptop, switches to Spelling Mode, and signs her answers
          straight into the webcam. Handshapes become letters, letters become words. When she has
          a full answer built, one click runs AI Polish: the grammar engine and a fast LLM take
          her raw, ASL-order signing and reconstruct it into a complete, natural-sounding English
          sentence — on screen, in real time. She turns the laptop around so the interviewer can
          read it.
        </p>
        <p className="mt-3 max-w-2xl text-[15px] leading-7 text-[var(--labs-text)]">
          Nothing to install on the interviewer&apos;s end. No video ever leaves Priya&apos;s
          machine — only hand-position coordinates are sent to HandFlow&apos;s server for
          recognition, and the only thing that ever reaches the other side of the table is text.
          Priya runs her own interview, at her own pace.
        </p>
      </div>

      {/* ── Availability + compatibility ── */}
      <div className="mb-10 grid gap-3 sm:grid-cols-2">
        <div
          className="rounded-[10px] border p-4"
          style={{ borderColor: "var(--labs-line)", backgroundColor: "var(--labs-panel)" }}
        >
          <SectionLabel>Availability</SectionLabel>
          <p className="mt-2 text-sm leading-6 text-[var(--labs-muted)]">
            Free to use right now at{" "}
            <Link href="/translate" className="text-white underline decoration-[#3B82F6]/60 underline-offset-4">
              /translate
            </Link>{" "}
            — no account required to start signing. Signing in is only needed if you want to
            save session history for later.
          </p>
        </div>
        <div
          className="rounded-[10px] border p-4"
          style={{ borderColor: "var(--labs-line)", backgroundColor: "var(--labs-panel)" }}
        >
          <SectionLabel>Compatibility</SectionLabel>
          <p className="mt-2 text-sm leading-6 text-[var(--labs-muted)]">
            Built and verified in desktop Chrome. Other Chromium-based browsers (Edge, Brave)
            should work the same way; Firefox and Safari haven&apos;t been verified yet. No
            plugin or extra hardware needed — a standard webcam is enough.
          </p>
        </div>
      </div>

      <div className="mb-5 flex items-center gap-3">
        <SectionLabel>Access Files</SectionLabel>
        <span className="h-px flex-1 bg-[var(--labs-line)]" />
        <Link href="/translate" className="labs-mono text-[10px] text-[var(--labs-label)] transition-colors hover:text-white">
          Launch App +
        </Link>
      </div>

      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {ACTS.map((act) => (
          <ActCard key={act.key} act={act} onOpen={onOpen} />
        ))}
      </div>

      <div className="mt-12 flex flex-col items-center gap-3">
        <Link
          href="/"
          className="labs-mono rounded-[2px] border border-[var(--labs-label)]/50 px-8 py-3 text-[10px] text-[var(--labs-label)] transition-colors hover:bg-[var(--labs-label)]/10 hover:text-white"
        >
          Why HANDFLOW?
        </Link>
        <span className="h-1.5 w-1.5 rounded-full bg-[var(--labs-line)]" aria-hidden="true" />
      </div>
    </div>
  );
}
