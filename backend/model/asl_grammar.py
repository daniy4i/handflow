from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional


class ASLGrammarEngine:
    def __init__(self, vocabulary_path: str) -> None:
        self.vocabulary_path = Path(vocabulary_path)
        self.vocabulary: dict[str, dict[str, Any]] = {}
        self.synonym_lookup: dict[str, str] = {}
        self.reverse_lookup: dict[str, list[str]] = {}
        self.word_list: list[str] = []
        self.is_loaded = False

        self._load_vocabulary()

    def _load_vocabulary(self) -> None:
        if not self.vocabulary_path.exists():
            return

        raw_data = json.loads(self.vocabulary_path.read_text(encoding="utf-8"))
        if not isinstance(raw_data, dict):
            raise ValueError("ASL vocabulary must be a JSON object")

        self.vocabulary = {
            self._normalize_word(primary): {
                "synonyms": [
                    self._normalize_word(synonym)
                    for synonym in entry.get("synonyms", [])
                    if isinstance(synonym, str)
                ],
                "category": str(entry.get("category", "other")),
                "fingerspelled": bool(entry.get("fingerspelled", False)),
                "compound": bool(entry.get("compound", False)),
                "common": bool(entry.get("common", False)),
            }
            for primary, entry in raw_data.items()
            if isinstance(primary, str) and isinstance(entry, dict)
        }

        for primary, entry in self.vocabulary.items():
            all_words = [primary, *entry["synonyms"]]
            self.reverse_lookup[primary] = sorted(set(all_words))
            for word in all_words:
                self.synonym_lookup[word] = primary

        self.word_list = sorted(self.synonym_lookup)
        self.is_loaded = True

    @staticmethod
    def _normalize_word(word: str) -> str:
        return " ".join(word.strip().lower().split())

    @staticmethod
    def _tokenize(raw_text: str) -> list[str]:
        return re.findall(r"[#a-zA-Z0-9']+", raw_text.lower())

    def resolve_synonyms(self, word: str) -> Optional[dict[str, Any]]:
        """
        Given any word, find its ASL sign entry.
        Returns primary sign, synonyms, category, and metadata. Returns None if unknown.
        """
        normalized = self._normalize_word(word)
        primary = self.synonym_lookup.get(normalized)

        if not primary:
            return None

        entry = self.vocabulary[primary]
        return {
            "primary": primary,
            "synonyms": entry["synonyms"],
            "category": entry["category"],
            "fingerspelled": entry["fingerspelled"],
            "compound": entry["compound"],
            "common": entry["common"],
        }

    def get_autocomplete_candidates(
        self,
        partial: str,
        context_words: list[str],
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Given partial spelling and sentence context, return ranked word candidates.
        Searches known ASL vocabulary words, then ranks by commonness, primary-sign
        status, and context category overlap.
        """
        normalized_partial = self._normalize_word(partial)
        if len(normalized_partial) < 1:
            return []

        context_categories = {
            resolved["category"]
            for word in context_words
            if (resolved := self.resolve_synonyms(word))
        }

        candidates: list[tuple[int, str, dict[str, Any]]] = []
        for word in self.word_list:
            if not word.startswith(normalized_partial):
                continue

            resolved = self.resolve_synonyms(word)
            if not resolved:
                continue

            score = 0
            score += 500 if word == normalized_partial else 0
            score += 100 if word.startswith(normalized_partial) else 0
            score += 25 if resolved["common"] else 0
            score += 15 if word == resolved["primary"] else 0
            score += 10 if resolved["category"] in context_categories else 0
            score -= len(word)

            candidates.append((score, word, resolved))

        candidates.sort(key=lambda item: (-item[0], item[1]))

        results: list[dict[str, Any]] = []
        seen: set[str] = set()
        for _, word, resolved in candidates:
            key = word.upper()
            if key in seen:
                continue
            seen.add(key)
            results.append(
                {
                    "word": key,
                    "primary": resolved["primary"],
                    "synonyms": resolved["synonyms"],
                    "category": resolved["category"],
                    "common": resolved["common"],
                }
            )
            if len(results) >= limit:
                break

        return results

    def get_dictionary_entry(self, word: str) -> Optional[dict[str, Any]]:
        resolved = self.resolve_synonyms(word)
        if not resolved:
            return None

        primary = resolved["primary"]
        return {
            "word": self._normalize_word(word),
            "primary": primary,
            "synonyms": resolved["synonyms"],
            "category": resolved["category"],
            "fingerspelled": resolved["fingerspelled"],
            "compound": resolved["compound"],
            "common": resolved["common"],
            "usage_examples": self._usage_examples(primary, resolved["category"]),
        }

    @staticmethod
    def _usage_examples(primary: str, category: str) -> list[str]:
        examples = {
            "afraid": [
                "ASL: I AFRAID",
                "English: I am scared.",
            ],
            "good": [
                "ASL: I FINE",
                "English: I am fine.",
            ],
            "want": [
                "ASL: APPLE I WANT",
                "English: I want an apple.",
            ],
            "go": [
                "ASL: YESTERDAY I GO STORE",
                "English: I went to the store yesterday.",
            ],
            "name": [
                "ASL: YOU NAME WHAT",
                "English: What is your name?",
            ],
        }
        if primary in examples:
            return examples[primary]
        if category == "emotion":
            return [f"ASL: I {primary.upper()}", f"English: I am {primary}."]
        if category == "question":
            return [f"ASL: YOU {primary.upper()}", f"English: {primary.title()}?"]
        return [f"ASL sign: {primary.upper()}", f"English gloss: {primary}"]

    def get_asl_grammar_prompt(self) -> str:
        """
        Returns the system prompt for AI polish: the required ASL-to-English
        reconstruction persona, followed by the ASL grammar rules the model
        must apply when reordering raw ASL-order text into English.
        """
        return """You are an ASL-to-English reconstruction assistant. Convert raw ASL gloss or ASL-order text into natural English. Preserve meaning. Do not add facts. Keep the sentence concise, clear, and readable. If input is incomplete, produce the most likely natural English version without overexplaining.

ASL Grammar Rules you MUST apply:
1. Topic-comment structure — ASL states the topic first, then comments on it; reorder to natural English subject-verb-object order
   Example: "APPLE I WANT" → "I want an apple"
2. Time signs often come first — reconstruct English tense from time words instead of leaving them as a leading phrase
   Example: "YESTERDAY I GO STORE" → "I went to the store yesterday"
3. No articles — ASL has no a/an/the; add them where English requires
   Example: "I HAVE CAT" → "I have a cat"
4. No "to be" verbs — ASL omits is/am/are/was/were; add them as needed
   Example: "I HAPPY" → "I am happy"
5. WH-words often go at the end in ASL, but at the beginning in English
   Example: "YOU NAME WHAT" → "What is your name?"
6. Negation with NOT/NONE — "NOT/NONE/NOTHING" + word becomes don't/doesn't/isn't/no
   Example: "I NOT UNDERSTAND" → "I don't understand"
7. ASL sign synonyms — one sign can map to multiple English words; choose the one that fits context

Input will be raw ASL-order words from a sign language translator.
Output: natural, grammatically correct English sentence.
Preserve the meaning exactly — do not invent details that were not signed. Return ONLY the English sentence."""

    def extract_asl_words(self, raw_text: str) -> list[dict[str, Any]]:
        """
        Takes raw detected text and maps each word to its ASL dictionary entry.
        """
        tokens = self._tokenize(raw_text)
        extracted: list[dict[str, Any]] = []
        max_phrase_length = max(
            (len(word.split()) for word in self.synonym_lookup),
            default=1,
        )
        index = 0

        while index < len(tokens):
            matched_word = ""
            matched_resolved: Optional[dict[str, Any]] = None

            for size in range(min(max_phrase_length, len(tokens) - index), 0, -1):
                candidate = " ".join(tokens[index : index + size])
                resolved = self.resolve_synonyms(candidate)
                if resolved:
                    matched_word = candidate
                    matched_resolved = resolved
                    index += size
                    break

            if not matched_word:
                matched_word = tokens[index]
                index += 1

            resolved = matched_resolved or self.resolve_synonyms(matched_word)
            extracted.append(
                {
                    "word": matched_word,
                    "sign": resolved,
                    "known": resolved is not None,
                }
            )

        return extracted
