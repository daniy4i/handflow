"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { BookOpen, Loader2, Search, X } from "lucide-react";

import { useCloseOnEscape } from "@/src/hooks/useCloseOnEscape";
import { useFocusTrap } from "@/src/hooks/useFocusTrap";
import { API_URL } from "@/src/lib/env";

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

const CATEGORY_TABS = [
  { label: "All", value: "all" },
  { label: "Emotions", value: "emotion" },
  { label: "Actions", value: "action" },
  { label: "People", value: "person" },
  { label: "Time", value: "time" },
  { label: "Places", value: "place" },
  { label: "Questions", value: "question" },
];

const GRAMMAR_RULES = [
  '① No "to be" verbs — "I HAPPY" = "I am happy"',
  '② No articles — "I HAVE CAT" = "I have a cat"',
  '③ Topic-Comment order — "APPLE I WANT" = "I want an apple"',
  '④ Time words first — "YESTERDAY GO STORE" = "went to store yesterday"',
  "⑤ Questions: WH-sign goes at END in ASL",
  '⑥ Negation: add NOT before verb — "NOT UNDERSTAND"',
  "⑦ Synonyms: context picks the right English word",
];

function titleCase(value: string) {
  return value.replace(/\b\w/g, (letter) => letter.toUpperCase());
}

type DictionaryPanelProps = {
  buttonClassName?: string;
};

export default function DictionaryPanel({ buttonClassName }: DictionaryPanelProps = {}) {
  const [isOpen, setIsOpen] = useState(false);
  const panelRef = useRef<HTMLElement | null>(null);
  useCloseOnEscape(isOpen, () => setIsOpen(false));
  useFocusTrap(isOpen, panelRef);
  const [query, setQuery] = useState("");
  const [entry, setEntry] = useState<DictionaryEntry | null>(null);
  const [lookupError, setLookupError] = useState("");
  const [isSearching, setIsSearching] = useState(false);
  const [activeCategory, setActiveCategory] = useState("all");
  const [browseWords, setBrowseWords] = useState<BrowseWord[]>([]);
  const [isBrowsing, setIsBrowsing] = useState(false);
  const [grammarOpen, setGrammarOpen] = useState(false);

  const searchWord = async (word: string) => {
    const nextWord = word.trim();
    if (!nextWord) {
      return;
    }

    setQuery(nextWord);
    setIsSearching(true);
    setLookupError("");

    try {
      const response = await fetch(
        `${API_URL}/api/dictionary/lookup?word=${encodeURIComponent(nextWord)}`,
      );
      if (!response.ok) {
        throw new Error("No dictionary entry found");
      }
      setEntry((await response.json()) as DictionaryEntry);
    } catch (error) {
      setEntry(null);
      setLookupError(error instanceof Error ? error.message : "Lookup failed");
    } finally {
      setIsSearching(false);
    }
  };

  useEffect(() => {
    if (!isOpen) {
      return;
    }

    const controller = new AbortController();
    setIsBrowsing(true);

    void fetch(`${API_URL}/api/dictionary/browse?category=${activeCategory}&limit=120`, {
      signal: controller.signal,
    })
      .then((response) => (response.ok ? response.json() : { words: [] }))
      .then((data: { words?: BrowseWord[] }) => {
        setBrowseWords(data.words ?? []);
      })
      .catch(() => setBrowseWords([]))
      .finally(() => setIsBrowsing(false));

    return () => controller.abort();
  }, [activeCategory, isOpen]);

  const emoji = useMemo(() => {
    if (!entry) {
      return "📖";
    }

    if (entry.category === "emotion") {
      return "😰";
    }
    if (entry.category === "question") {
      return "❓";
    }
    if (entry.category === "time") {
      return "⏱";
    }
    if (entry.category === "person") {
      return "👤";
    }
    if (entry.category === "action") {
      return "✋";
    }
    return "🤟";
  }, [entry]);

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
        <BookOpen className="h-4 w-4" aria-hidden="true" />
        <span className="hidden lg:inline">Dictionary</span>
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
        className={`fixed inset-x-0 bottom-0 z-50 flex max-h-[92dvh] w-full flex-col rounded-t-[30px] border-t border-[#262626] bg-[#141414] text-white shadow-2xl shadow-black/50 transition-transform duration-300 md:inset-x-auto md:bottom-0 md:left-0 md:top-0 md:h-dvh md:max-h-none md:max-w-xl md:rounded-none md:border-r md:border-t-0 ${
          isOpen ? "translate-y-0 md:translate-x-0" : "translate-y-full md:-translate-x-full md:translate-y-0"
        }`}
        aria-label="ASL dictionary"
      >
        <header className="flex items-center justify-between border-b border-[#262626] px-5 py-4">
          <div>
            <p className="text-lg font-semibold">ASL Dictionary</p>
            <p className="text-sm text-[#999999]">Look up signs, synonyms, and grammar.</p>
          </div>
          <button
            type="button"
            onClick={() => setIsOpen(false)}
            className="grid h-9 w-9 place-items-center rounded-full bg-[#1c1c1c] text-white/75 transition hover:text-white"
            aria-label="Close dictionary"
          >
            <X className="h-4 w-4" aria-hidden="true" />
          </button>
        </header>

        <div className="flex-1 space-y-5 overflow-y-auto p-5">
          <form
            className="flex gap-2"
            onSubmit={(event) => {
              event.preventDefault();
              void searchWord(query);
            }}
          >
            <div className="relative min-w-0 flex-1">
              <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[#999999]" />
              <input
                value={query}
                onChange={(event) => setQuery(event.target.value)}
                placeholder="Search any English word..."
                className="h-11 w-full rounded-full border border-[#262626] bg-[#090909] pl-10 pr-4 text-sm text-white outline-none transition placeholder:text-[#666] focus:border-[#0099ff]"
              />
            </div>
            <button
              type="submit"
              className="grid h-11 w-11 place-items-center rounded-full bg-white text-black transition hover:bg-white/88"
              aria-label="Search dictionary"
            >
              {isSearching ? (
                <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              ) : (
                <Search className="h-4 w-4" aria-hidden="true" />
              )}
            </button>
          </form>

          {entry && (
            <section className="word-fly-in rounded-[24px] border border-[#262626] bg-[#090909] p-5">
              <div className="flex items-start justify-between gap-4">
                <div>
                  <h2 className="text-2xl font-semibold tracking-normal">
                    <span className="mr-2" aria-hidden="true">
                      {emoji}
                    </span>
                    {entry.primary.toUpperCase()}
                  </h2>
                  <p className="mt-2 text-sm text-[#999999]">
                    Category:{" "}
                    <span className="rounded-full bg-[#0099ff]/10 px-2 py-0.5 text-white">
                      {titleCase(entry.category)}
                    </span>
                  </p>
                </div>
                {entry.common && (
                  <span className="rounded-full bg-[#EAB308]/12 px-3 py-1 text-xs text-yellow-100">
                    ⚡ High frequency
                  </span>
                )}
              </div>

              <div className="mt-4 space-y-3 text-sm leading-6 text-[#cfcfcf]">
                <p>
                  <span className="text-[#999999]">Synonyms:</span>{" "}
                  {entry.synonyms.length ? entry.synonyms.join(", ") : "None listed"}
                </p>
                <p>
                  <span className="text-[#999999]">Flags:</span>{" "}
                  {entry.common ? "Common word ✓" : "Specialized word"}
                  {entry.compound ? " · Compound sign" : ""}
                  {entry.fingerspelled ? " · Usually fingerspelled" : ""}
                </p>
                <p className="rounded-[18px] border border-[#262626] bg-[#141414] p-3 text-[#999999]">
                  Tip: One ASL sign can cover multiple English words. Context chooses the
                  best English translation.
                </p>
              </div>
            </section>
          )}

          {lookupError && (
            <p className="rounded-[18px] border border-red-400/20 bg-red-500/10 p-3 text-sm text-red-100">
              {lookupError}
            </p>
          )}

          <section className="space-y-3">
            <div className="flex flex-wrap gap-2">
              {CATEGORY_TABS.map((tab) => (
                <button
                  key={tab.value}
                  type="button"
                  onClick={() => setActiveCategory(tab.value)}
                  className={`rounded-full px-3 py-1.5 text-sm transition ${
                    activeCategory === tab.value
                      ? "bg-white text-black"
                      : "bg-[#090909] text-[#999999] hover:text-white"
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <div className="min-h-32 rounded-[24px] border border-[#262626] bg-[#090909] p-4">
              {isBrowsing ? (
                <div className="grid h-28 place-items-center text-[#999999]" role="status">
                  <Loader2 className="h-5 w-5 animate-spin" aria-hidden="true" />
                  <span className="sr-only">Loading words</span>
                </div>
              ) : (
                <div className="flex flex-wrap gap-2">
                  {browseWords.map((item) => (
                    <button
                      key={`${item.category}-${item.word}`}
                      type="button"
                      onClick={() => void searchWord(item.word)}
                      className="rounded-full border border-[#262626] bg-[#141414] px-3 py-1.5 text-sm text-white transition hover:border-[#0099ff]/60"
                    >
                      {item.word}
                      {item.common && <span className="ml-1 text-[#EAB308]">⚡</span>}
                    </button>
                  ))}
                </div>
              )}
            </div>
          </section>

          <section className="rounded-[24px] border border-[#262626] bg-[#090909]">
            <button
              type="button"
              onClick={() => setGrammarOpen((current) => !current)}
              className="flex w-full items-center justify-between px-4 py-3 text-left text-sm font-medium"
            >
              ASL Grammar Quick Reference
              <span className="text-[#999999]">{grammarOpen ? "▲" : "▼"}</span>
            </button>
            {grammarOpen && (
              <div className="space-y-2 border-t border-[#262626] p-4 text-sm leading-6 text-[#cfcfcf]">
                {GRAMMAR_RULES.map((rule) => (
                  <p key={rule}>{rule}</p>
                ))}
              </div>
            )}
          </section>
        </div>
      </aside>
    </>
  );
}
