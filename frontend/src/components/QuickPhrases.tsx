"use client";

import { useEffect, useMemo, useState } from "react";
import { ChevronDown, ChevronUp, Loader2, Search, Zap } from "lucide-react";

import { API_URL } from "@/src/lib/env";

const RECENT_KEY = "handflow.recentPhrases";

type Phrase = {
  asl: string;
  english: string;
  category: string;
  emoji: string;
  priority: number;
};

type QuickPhrasesProps = {
  onSelectPhrase: (phrase: string) => void;
};

const CATEGORY_TABS = [
  { label: "All", value: "all" },
  { label: "Greetings", value: "greeting" },
  { label: "Needs", value: "need" },
  { label: "Questions", value: "question" },
  { label: "Feelings", value: "feeling" },
  { label: "Commands", value: "command" },
  { label: "Health", value: "health" },
  { label: "Work", value: "work" },
  { label: "School", value: "school" },
];

function readRecentPhrases() {
  if (typeof window === "undefined") {
    return [];
  }

  try {
    return JSON.parse(localStorage.getItem(RECENT_KEY) ?? "[]") as Phrase[];
  } catch {
    return [];
  }
}

function saveRecentPhrases(phrase: Phrase) {
  const recent = readRecentPhrases().filter((item) => item.asl !== phrase.asl);
  const nextRecent = [phrase, ...recent].slice(0, 5);
  localStorage.setItem(RECENT_KEY, JSON.stringify(nextRecent));
  return nextRecent;
}

export default function QuickPhrases({ onSelectPhrase }: QuickPhrasesProps) {
  const [isOpen, setIsOpen] = useState(false);
  const [activeCategory, setActiveCategory] = useState("all");
  const [phrases, setPhrases] = useState<Phrase[]>([]);
  const [recentPhrases, setRecentPhrases] = useState<Phrase[]>([]);
  const [search, setSearch] = useState("");
  const [isLoading, setIsLoading] = useState(false);

  useEffect(() => {
    setRecentPhrases(readRecentPhrases());
  }, []);

  useEffect(() => {
    if (!isOpen || activeCategory === "recent") {
      return;
    }

    const controller = new AbortController();
    setIsLoading(true);

    void fetch(`${API_URL}/api/phrases?category=${activeCategory}`, {
      signal: controller.signal,
    })
      .then((response) => (response.ok ? response.json() : { phrases: [] }))
      .then((data: { phrases?: Phrase[] }) => {
        setPhrases(data.phrases ?? []);
      })
      .catch(() => setPhrases([]))
      .finally(() => setIsLoading(false));

    return () => controller.abort();
  }, [activeCategory, isOpen]);

  const visiblePhrases = useMemo(() => {
    const source = activeCategory === "recent" ? recentPhrases : phrases;
    const normalizedSearch = search.trim().toLowerCase();

    if (!normalizedSearch) {
      return source;
    }

    return source.filter((phrase) => {
      return (
        phrase.asl.toLowerCase().includes(normalizedSearch) ||
        phrase.english.toLowerCase().includes(normalizedSearch) ||
        phrase.category.toLowerCase().includes(normalizedSearch)
      );
    });
  }, [activeCategory, phrases, recentPhrases, search]);

  const selectPhrase = (phrase: Phrase) => {
    onSelectPhrase(phrase.english);
    setRecentPhrases(saveRecentPhrases(phrase));
  };

  return (
    <section className="rounded-[20px] border border-[#262626] bg-[#090909]">
      <button
        type="button"
        onClick={() => setIsOpen((current) => !current)}
        className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left text-sm font-medium text-[#F9FAFB]"
      >
        <span className="inline-flex items-center gap-2">
          <Zap className="h-4 w-4 text-[#0099ff]" aria-hidden="true" />
          Quick Phrases
        </span>
        {isOpen ? (
          <ChevronUp className="h-4 w-4 text-[#999999]" aria-hidden="true" />
        ) : (
          <ChevronDown className="h-4 w-4 text-[#999999]" aria-hidden="true" />
        )}
      </button>

      {isOpen && (
        <div className="space-y-3 border-t border-[#1a1a1a] p-3">
          <div className="relative">
            <Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-[#777777]" />
            <input
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Search phrases..."
              className="h-10 w-full rounded-full border border-[#262626] bg-[#111111] pl-10 pr-4 text-sm text-white outline-none transition placeholder:text-[#666666] focus:border-[#0099ff]"
            />
          </div>

          <div className="flex gap-2 overflow-x-auto pb-1">
            <button
              type="button"
              onClick={() => setActiveCategory("recent")}
              className={`shrink-0 rounded-full px-3 py-1.5 text-xs font-medium transition ${
                activeCategory === "recent"
                  ? "bg-[#0099ff] text-white"
                  : "border border-[#262626] bg-[#141414] text-[#999999] hover:text-white"
              }`}
            >
              Recent
            </button>
            {CATEGORY_TABS.map((tab) => (
              <button
                key={tab.value}
                type="button"
                onClick={() => setActiveCategory(tab.value)}
                className={`shrink-0 rounded-full px-3 py-1.5 text-xs font-medium transition ${
                  activeCategory === tab.value
                    ? "bg-[#0099ff] text-white"
                    : "border border-[#262626] bg-[#141414] text-[#999999] hover:text-white"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {isLoading ? (
            <div className="flex items-center justify-center gap-2 rounded-[16px] border border-[#1f1f1f] bg-[#111111] p-5 text-sm text-[#999999]">
              <Loader2 className="h-4 w-4 animate-spin" />
              Loading phrases
            </div>
          ) : visiblePhrases.length ? (
            <div className="grid max-h-72 grid-cols-1 gap-2 overflow-y-auto sm:grid-cols-2">
              {visiblePhrases.map((phrase) => (
                <button
                  key={`${phrase.asl}-${phrase.english}`}
                  type="button"
                  onClick={() => selectPhrase(phrase)}
                  className="quick-phrase-pop rounded-[16px] border border-[#262626] bg-[#141414] px-3 py-2 text-left transition hover:border-[#0099ff]/55 hover:bg-[#1c1c1c]"
                >
                  <span className="flex items-start gap-2">
                    <span className="text-lg leading-6" aria-hidden="true">
                      {phrase.emoji}
                    </span>
                    <span className="min-w-0">
                      <span className="block truncate text-sm font-semibold text-[#F9FAFB]">
                        {phrase.english}
                      </span>
                      <span className="mt-0.5 block truncate font-mono text-[11px] uppercase tracking-normal text-[#777777]">
                        {phrase.asl}
                      </span>
                    </span>
                  </span>
                </button>
              ))}
            </div>
          ) : (
            <div className="rounded-[16px] border border-[#1f1f1f] bg-[#111111] p-5 text-center text-sm text-[#777777]">
              {activeCategory === "recent"
                ? "No recent phrases yet."
                : "No matching phrases found."}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
