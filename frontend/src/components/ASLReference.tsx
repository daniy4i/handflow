"use client";

import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ChevronDown, ChevronUp, Loader2, X } from "lucide-react";

import { useCloseOnEscape } from "@/src/hooks/useCloseOnEscape";
import { useFocusTrap } from "@/src/hooks/useFocusTrap";
import { API_URL } from "@/src/lib/env";

type ASLReferenceProps = {
  currentLetter: string;
  buttonClassName?: string;
};

type SectionKey = "alphabet" | "numbers" | "common" | "grammar" | "fingerspelled";

type DictionaryEntry = {
  word: string;
  primary: string;
  synonyms: string[];
  category: string;
  common: boolean;
  fingerspelled: boolean;
  compound: boolean;
  usage_examples: string[];
};

type BrowseWord = {
  word: string;
  category: string;
  common: boolean;
};

const OPEN_SECTION_KEY = "handflow.aslGuide.openSection";
const LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("");
const NUMBERS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10"];

const SECTION_TITLES: Record<SectionKey, string> = {
  alphabet: "Alphabet",
  numbers: "Numbers",
  common: "Common Signs",
  grammar: "ASL Grammar Tips",
  fingerspelled: "Fingerspelled Words",
};

const GRAMMAR_RULES = [
  {
    title: 'No "to be" verbs',
    before: "I HAPPY",
    after: "I am happy.",
  },
  {
    title: "No articles",
    before: "I HAVE CAT",
    after: "I have a cat.",
  },
  {
    title: "Topic-comment order",
    before: "APPLE I WANT",
    after: "I want an apple.",
  },
  {
    title: "Time words first",
    before: "YESTERDAY I GO STORE",
    after: "Yesterday I went to the store.",
  },
  {
    title: "WH questions end in ASL",
    before: "YOU NAME WHAT",
    after: "What is your name?",
  },
  {
    title: "Negation uses NOT/NONE",
    before: "I NOT UNDERSTAND",
    after: "I don't understand.",
  },
  {
    title: "Synonyms need context",
    before: "GOOD",
    after: "Good, great, excellent, nice, or fine.",
  },
];

const FINGERSPELLED_WORDS = [
  "#BACK",
  "#JOB",
  "#OR",
  "#WILL",
  "#WOW",
  "Names",
  "New English words",
  "Brands",
  "Places without established signs",
];

const HANDSHAPE_HINTS: Record<string, string> = {
  good: "Flat hand from mouth outward",
  bad: "Flat hand turns downward",
  yes: "S fist nodding",
  no: "Index and middle finger close to thumb",
  help: "Thumb-up hand lifted by support hand",
  stop: "Flat hand strikes palm",
  please: "Flat hand circles on chest",
  thank: "Flat hand from chin outward",
  sorry: "Fist circles on chest",
  understand: "Index finger flicks upward",
  where: "Index finger waves side to side",
  when: "Index circles around index",
  why: "Dominant hand pulls from forehead",
  who: "Index near chin",
  happy: "Open hands brush upward on chest",
  sad: "Open hands move down face",
  angry: "Clawed hands from torso/face",
  afraid: "Hands open outward from chest",
  doctor: "Fingers tap wrist",
  work: "S fists tap together",
  school: "Flat hands clap",
  finish: "Open hands twist outward",
  morning: "Arm rises like sunrise",
  afternoon: "Bent hand over support arm",
  night: "Curved hand descends over support arm",
};

function titleCase(value: string) {
  return value.replace(/_/g, " ").replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function categoryLabel(value: string) {
  const labels: Record<string, string> = {
    emotion: "Emotion",
    feeling: "Feeling",
    description: "Descriptor",
    descriptor: "Descriptor",
    action: "Action",
    person: "People",
    people: "People",
    time: "Time",
    place: "Place",
    question: "Question",
    health: "Health",
    school: "School",
    work: "Work",
  };
  return labels[value] ?? titleCase(value);
}

function HandGlyph({ label, active = false }: { label: string; active?: boolean }) {
  const seed = label.charCodeAt(0) + label.length * 7;
  const raised = Array.from({ length: 5 }, (_, finger) => (seed + finger) % 3 !== 0);

  return (
    <svg
      viewBox="0 0 64 64"
      className={`h-14 w-14 ${active ? "drop-shadow-[0_0_14px_rgba(0,153,255,0.7)]" : ""}`}
      role="img"
      aria-label={`${label} ASL handshape`}
    >
      <title>{`${label} ASL handshape`}</title>
      <g fill="none" stroke="currentColor" strokeLinecap="round" strokeLinejoin="round">
        {raised.map((isRaised, finger) => {
          const x = 16 + finger * 8;
          const top = isRaised ? 8 + (finger % 2) * 3 : 25 + (finger % 2) * 2;
          return (
            <path
              key={finger}
              d={`M${x} 35 C${x - 2} 25 ${x - 1} ${top} ${x + 2} ${top} C${x + 6} ${top} ${x + 6} 25 ${x + 4} 36`}
              strokeWidth={isRaised ? 4 : 3}
              opacity={isRaised ? 1 : 0.55}
            />
          );
        })}
        <path
          d="M18 35 C16 43 19 56 32 57 C45 58 50 47 46 36 C41 42 25 42 18 35Z"
          fill="currentColor"
          opacity="0.16"
          strokeWidth="3"
        />
        <path d="M13 40 C7 34 8 25 15 26 C19 28 20 34 18 39" strokeWidth="4" />
      </g>
      <text x="32" y="51" textAnchor="middle" className="fill-current text-[14px] font-bold">
        {label}
      </text>
    </svg>
  );
}

function AccordionSection({
  id,
  title,
  activeSection,
  setActiveSection,
  children,
}: {
  id: SectionKey;
  title: string;
  activeSection: SectionKey;
  setActiveSection: (section: SectionKey) => void;
  children: ReactNode;
}) {
  const isOpen = activeSection === id;

  return (
    <section className="rounded-[20px] border border-[#262626] bg-[#090909]">
      <button
        type="button"
        onClick={() => setActiveSection(id)}
        className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left"
      >
        <span>
          <span className="block text-sm font-semibold text-[#F9FAFB]">{title}</span>
          <span className="mt-0.5 block text-xs text-[#777777]">
            {isOpen ? "Expanded" : "Tap to expand"}
          </span>
        </span>
        {isOpen ? (
          <ChevronUp className="h-4 w-4 text-[#999999]" aria-hidden="true" />
        ) : (
          <ChevronDown className="h-4 w-4 text-[#999999]" aria-hidden="true" />
        )}
      </button>
      {isOpen && <div className="border-t border-[#1a1a1a] p-4">{children}</div>}
    </section>
  );
}

export default function ASLReference({ currentLetter, buttonClassName }: ASLReferenceProps) {
  const [isOpen, setIsOpen] = useState(false);
  const panelRef = useRef<HTMLElement | null>(null);
  useCloseOnEscape(isOpen, () => setIsOpen(false));
  useFocusTrap(isOpen, panelRef);
  const [activeSection, setActiveSectionState] = useState<SectionKey>("alphabet");
  const [commonSigns, setCommonSigns] = useState<DictionaryEntry[]>([]);
  const [isLoadingSigns, setIsLoadingSigns] = useState(false);
  const activeLetter = currentLetter.length === 1 ? currentLetter.toUpperCase() : "";

  useEffect(() => {
    const saved = localStorage.getItem(OPEN_SECTION_KEY) as SectionKey | null;
    if (saved && Object.keys(SECTION_TITLES).includes(saved)) {
      setActiveSectionState(saved);
    }
  }, []);

  useEffect(() => {
    if (!isOpen || commonSigns.length > 0) {
      return;
    }

    const controller = new AbortController();
    setIsLoadingSigns(true);

    void fetch(`${API_URL}/api/dictionary/browse?category=all&limit=50`, {
      signal: controller.signal,
    })
      .then((response) => (response.ok ? response.json() : { words: [] }))
      .then(async (data: { words?: BrowseWord[] }) => {
        const words = data.words ?? [];
        const hydrated = await Promise.all(
          words.slice(0, 50).map(async (item) => {
            const response = await fetch(
              `${API_URL}/api/dictionary/lookup?word=${encodeURIComponent(item.word)}`,
              { signal: controller.signal },
            );
            if (!response.ok) {
              return null;
            }
            return (await response.json()) as DictionaryEntry;
          }),
        );
        setCommonSigns(hydrated.filter((entry): entry is DictionaryEntry => Boolean(entry)));
      })
      .catch(() => setCommonSigns([]))
      .finally(() => setIsLoadingSigns(false));

    return () => controller.abort();
  }, [commonSigns.length, isOpen]);

  const setActiveSection = (section: SectionKey) => {
    setActiveSectionState(section);
    localStorage.setItem(OPEN_SECTION_KEY, section);
  };

  const groupedCommonSigns = useMemo(() => {
    return commonSigns.reduce<Record<string, DictionaryEntry[]>>((groups, sign) => {
      const key = categoryLabel(sign.category);
      groups[key] = groups[key] ? [...groups[key], sign] : [sign];
      return groups;
    }, {});
  }, [commonSigns]);

  return (
    <>
      <button
        type="button"
        onClick={() => setIsOpen(true)}
        className={
          buttonClassName ??
          "inline-flex h-11 items-center gap-2 rounded-full bg-[#141414] px-3 text-sm font-medium text-[#F9FAFB] transition hover:bg-[#1c1c1c]"
        }
      >
        <span aria-hidden="true">🤟</span>
        <span className="hidden lg:inline">ASL Guide</span>
      </button>

      <div
        className={`fixed inset-0 z-40 bg-black/55 transition-opacity duration-300 ${
          isOpen ? "opacity-100" : "pointer-events-none opacity-0"
        }`}
        onClick={() => setIsOpen(false)}
      />

      <aside
        ref={panelRef}
        tabIndex={-1}
        className={`fixed inset-x-0 bottom-0 z-50 flex max-h-[92dvh] w-full flex-col rounded-t-[30px] border-t border-[#262626] bg-[#141414] text-white shadow-2xl shadow-black/50 transition-transform duration-300 md:inset-x-auto md:bottom-0 md:left-0 md:top-0 md:h-dvh md:max-h-none md:max-w-2xl md:rounded-none md:border-r md:border-t-0 ${
          isOpen ? "translate-y-0 md:translate-x-0" : "translate-y-full md:-translate-x-full md:translate-y-0"
        }`}
        aria-label="ASL guide"
      >
        <header className="flex items-center justify-between border-b border-[#222] px-5 py-4">
          <div>
            <p className="text-lg font-semibold">ASL Guide</p>
            <p className="text-sm text-[#999999]">Alphabet, numbers, common signs, grammar.</p>
          </div>
          <button
            type="button"
            onClick={() => setIsOpen(false)}
            className="grid h-9 w-9 place-items-center rounded-full bg-[#1c1c1c] text-white/75 transition hover:text-white"
            aria-label="Close ASL guide"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </header>

        <div className="space-y-3 overflow-y-auto p-5">
          <AccordionSection
            id="alphabet"
            title="Section 1: Alphabet"
            activeSection={activeSection}
            setActiveSection={setActiveSection}
          >
            <p className="mb-4 text-sm leading-6 text-[#999999]">
              A-Z hand signs. The currently detected letter highlights in blue in real time.
            </p>
            <div className="grid grid-cols-3 gap-3 sm:grid-cols-4 md:grid-cols-5 lg:grid-cols-6">
              {LETTERS.map((letter) => {
                const isActive = activeLetter === letter;

                return (
                  <div
                    key={letter}
                    className={`rounded-[18px] border bg-[#111111] p-2 text-center transition ${
                      isActive
                        ? "border-[#0099ff] text-[#F9FAFB] shadow-[0_0_22px_rgba(0,153,255,0.45)]"
                        : "border-[#262626] text-[#999999]"
                    }`}
                  >
                    <div className="flex justify-center">
                      <HandGlyph label={letter} active={isActive} />
                    </div>
                    <p className="mt-1 font-mono text-xs font-semibold">{letter}</p>
                  </div>
                );
              })}
            </div>
          </AccordionSection>

          <AccordionSection
            id="numbers"
            title="Section 2: Numbers"
            activeSection={activeSection}
            setActiveSection={setActiveSection}
          >
            <p className="mb-4 rounded-[16px] border border-[#262626] bg-[#111111] p-3 text-sm leading-6 text-[#cfcfcf]">
              Numbers in ASL use specific handshapes. These are not just English digits;
              orientation and movement matter in real signing.
            </p>
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
              {NUMBERS.map((number) => (
                <div
                  key={number}
                  className="rounded-[18px] border border-[#262626] bg-[#111111] p-3 text-center text-[#F9FAFB]"
                >
                  <div className="flex justify-center">
                    <HandGlyph label={number} />
                  </div>
                  <p className="mt-2 font-mono text-sm font-semibold">{number}</p>
                </div>
              ))}
            </div>
          </AccordionSection>

          <AccordionSection
            id="common"
            title="Section 3: Common Signs"
            activeSection={activeSection}
            setActiveSection={setActiveSection}
          >
            {isLoadingSigns ? (
              <div className="flex items-center justify-center gap-2 rounded-[18px] border border-[#262626] bg-[#111111] p-6 text-sm text-[#999999]">
                <Loader2 className="h-4 w-4 animate-spin" />
                Loading dictionary signs
              </div>
            ) : commonSigns.length ? (
              <div className="space-y-5">
                {Object.entries(groupedCommonSigns).map(([category, signs]) => (
                  <div key={category}>
                    <h3 className="mb-2 text-xs font-semibold uppercase tracking-[0.18em] text-[#777777]">
                      {category}
                    </h3>
                    <div className="grid gap-3 sm:grid-cols-2">
                      {signs.map((sign) => (
                        <article
                          key={sign.primary}
                          className="rounded-[18px] border border-[#262626] bg-[#111111] p-4"
                        >
                          <h4 className="font-mono text-lg font-semibold uppercase tracking-normal text-white">
                            {sign.primary}
                          </h4>
                          <div className="my-2 h-px w-full bg-[#262626]" />
                          <p className="text-sm leading-6 text-[#cfcfcf]">
                            <span className="text-[#777777]">Synonyms:</span>{" "}
                            {sign.synonyms.length
                              ? sign.synonyms.slice(0, 6).join(", ")
                              : "None listed"}
                          </p>
                          <p className="mt-2 text-sm leading-6 text-[#cfcfcf]">
                            <span className="text-[#777777]">Handshape:</span>{" "}
                            {HANDSHAPE_HINTS[sign.primary.toLowerCase()] ?? "See live signing reference"}
                          </p>
                          <p className="mt-2 text-sm leading-6 text-[#cfcfcf]">
                            <span className="text-[#777777]">Category:</span>{" "}
                            {categoryLabel(sign.category)}
                          </p>
                        </article>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <div className="rounded-[18px] border border-[#262626] bg-[#111111] p-5 text-sm text-[#999999]">
                Dictionary signs are unavailable right now.
              </div>
            )}
          </AccordionSection>

          <AccordionSection
            id="grammar"
            title="Section 4: ASL Grammar Tips"
            activeSection={activeSection}
            setActiveSection={setActiveSection}
          >
            <div className="space-y-3">
              {GRAMMAR_RULES.map((rule, index) => (
                <article
                  key={rule.title}
                  className="rounded-[18px] border border-[#262626] bg-[#111111] p-4"
                >
                  <h3 className="text-sm font-semibold text-white">
                    {index + 1}. {rule.title}
                  </h3>
                  <div className="mt-3 grid gap-2 text-sm sm:grid-cols-2">
                    <p className="rounded-[14px] bg-[#090909] p-3 text-[#999999]">
                      ASL: <span className="font-mono text-[#F9FAFB]">{rule.before}</span>
                    </p>
                    <p className="rounded-[14px] bg-[#090909] p-3 text-[#999999]">
                      English: <span className="text-[#F9FAFB]">{rule.after}</span>
                    </p>
                  </div>
                </article>
              ))}
            </div>
          </AccordionSection>

          <AccordionSection
            id="fingerspelled"
            title="Section 5: Fingerspelled Words"
            activeSection={activeSection}
            setActiveSection={setActiveSection}
          >
            <p className="mb-4 rounded-[16px] border border-[#262626] bg-[#111111] p-3 text-sm leading-6 text-[#cfcfcf]">
              These words have no sign in this reference context, so spell them letter by
              letter. Names and new English words are commonly fingerspelled too.
            </p>
            <div className="flex flex-wrap gap-2">
              {FINGERSPELLED_WORDS.map((word) => (
                <span
                  key={word}
                  className="rounded-full border border-[#262626] bg-[#111111] px-3 py-1.5 font-mono text-sm text-[#F9FAFB]"
                >
                  {word}
                </span>
              ))}
            </div>
          </AccordionSection>
        </div>
      </aside>
    </>
  );
}
