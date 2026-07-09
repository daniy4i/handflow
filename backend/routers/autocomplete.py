# No `from __future__ import annotations` here — see the comment at the top
# of routers/polish.py for why: it breaks slowapi's @limiter.limit(...)
# body-parameter resolution (FastAPI ends up looking for `payload` as a
# query param instead of the request body).
import asyncio
import json
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from groq import AsyncGroq
from pydantic import BaseModel, Field

from config import get_asl_grammar, get_settings
from model.asl_grammar import ASLGrammarEngine
from rate_limit import limiter
from utils.json_utils import _extract_json_array


router = APIRouter(tags=["autocomplete"])
# NOTE: /autocomplete fires per-keystroke and its "fast" mode is a free
# local lookup (no LLM call at all — only "smart" mode calls Groq). 20/min
# is tight enough that normal typing speed can plausibly trip it even
# though most of those requests cost nothing. Set per an explicit request
# to tighten this; if live suggestions start 429ing during normal use,
# that's this value being too strict for the free path, not an attack.
AUTOCOMPLETE_RATE_LIMIT = "20/minute"
AUTOCORRECT_RATE_LIMIT = "30/minute"

MODEL = "llama-3.3-70b-versatile"
WORD_LIST_PATH = Path(__file__).resolve().parents[1] / "data" / "asl_word_list.txt"
_autocomplete_cache: dict[tuple[str, str, int], list[str]] = {}
_autocorrect_cache: dict[str, dict[str, object]] = {}
EMERGENCY_FALLBACK_WORDS = [
    "HELLO",
    "HELP",
    "HER",
    "YES",
    "YOU",
    "YOUR",
    "THANK",
    "THE",
    "THINK",
    "NAME",
    "NEED",
    "NO",
    "STOP",
    "PLEASE",
    "WATER",
    "EAT",
    "DRINK",
    "GOOD",
    "WAIT",
    "WHAT",
    "WHO",
]
COMMON_CORRECTIONS = {
    "NAM": "NAME",
    "THNKS": "THANKS",
    "PLS": "PLEASE",
    "HELO": "HELLO",
    "WATR": "WATER",
}
AUTOCOMPLETE_PRIORITY = {
    "HE": ["HELP", "HELLO", "HERE", "HEAR", "HEART"],
    "HEL": ["HELLO", "HELP", "HELD", "HEALTH"],
    "DA": ["DAVID", "DANA"],
    "DAN": ["DAN", "DANA"],
}


# A partial word or in-progress sentence is realistically short — these caps
# are generous headroom against an oversized payload, especially for
# autocorrect's "smart" mode, which can call a paid third-party API.
MAX_WORD_LENGTH = 100
MAX_SENTENCE_LENGTH = 2000


class AutocompleteRequest(BaseModel):
    partial_word: str = Field(default="", max_length=MAX_WORD_LENGTH)
    sentence_context: str = Field(default="", max_length=MAX_SENTENCE_LENGTH)
    mode: str = Field(default="fast", pattern="^(fast|smart)$")
    top_n: int = Field(default=3, ge=1, le=5)


class AutocorrectRequest(BaseModel):
    sentence: str = Field(default="", max_length=MAX_SENTENCE_LENGTH)


def _extract_json_object(text: str) -> dict[str, object]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return {}

    parsed = json.loads(text[start : end + 1])
    return parsed if isinstance(parsed, dict) else {}


@lru_cache(maxsize=1)
def _load_vocabulary_words() -> list[str]:
    if not WORD_LIST_PATH.exists():
        return EMERGENCY_FALLBACK_WORDS

    words = [
        line.strip().upper()
        for line in WORD_LIST_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return sorted(set(words)) or EMERGENCY_FALLBACK_WORDS


def _word_info(word: str, grammar: ASLGrammarEngine) -> dict[str, object]:
    entry = grammar.get_dictionary_entry(word)
    if entry:
        return {
            "synonyms": entry["synonyms"],
            "category": entry["category"],
            "common": entry["common"],
        }

    return {"synonyms": [], "category": "other", "common": False}


def _dictionary_info(words: list[str], grammar: ASLGrammarEngine) -> dict[str, object]:
    if not words:
        return {}
    top_word = words[0].lower()
    return {top_word: _word_info(top_word, grammar)}


def _fallback_suggestions(partial: str, top_n: int) -> list[str]:
    if len(partial) < 1:
        return []

    words = _load_vocabulary_words()
    prefix_matches = [word for word in words if word.startswith(partial)]
    contains_matches = [
        word for word in words if partial in word and not word.startswith(partial)
    ]
    return [*prefix_matches, *contains_matches][:top_n]


def _fallback_candidates(
    partial: str,
    context_words: list[str],
    top_n: int,
    grammar: ASLGrammarEngine,
) -> list[dict[str, object]]:
    normalized_partial = partial.strip().upper()
    if len(normalized_partial) < 1:
        return []

    priority_words = AUTOCOMPLETE_PRIORITY.get(normalized_partial, [])
    if priority_words:
        return [
            {
                "word": word,
                "primary": word.lower(),
                "synonyms": list((grammar.resolve_synonyms(word.lower()) or {}).get("synonyms", [])),
                "category": str((grammar.resolve_synonyms(word.lower()) or {}).get("category", "other")),
                "common": bool((grammar.resolve_synonyms(word.lower()) or {}).get("common", False)),
            }
            for word in priority_words[:top_n]
            if word.startswith(normalized_partial)
        ]

    context_categories = {
        resolved["category"]
        for word in context_words
        if (resolved := grammar.resolve_synonyms(word))
    }
    scored: list[tuple[int, str, dict[str, object]]] = []

    for word in _load_vocabulary_words():
        if not word.startswith(normalized_partial):
            continue

        resolved = grammar.resolve_synonyms(word)
        info = resolved or {
            "primary": word.lower(),
            "synonyms": [],
            "category": "other",
            "common": False,
        }
        score = 0
        if word in priority_words:
            score += 1000 - priority_words.index(word)
        score += 500 if word == normalized_partial else 0
        score += 100
        score += 25 if info.get("common") else 0
        score += 15 if word.lower() == info.get("primary") else 0
        score += 10 if info.get("category") in context_categories else 0
        score -= len(word)
        scored.append((score, word, info))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [
        {
            "word": word,
            "primary": str(info.get("primary", word.lower())),
            "synonyms": list(info.get("synonyms", [])),
            "category": str(info.get("category", "other")),
            "common": bool(info.get("common", False)),
        }
        for _, word, info in scored[:top_n]
    ]


async def _smart_suggestions(
    partial: str,
    context: str,
    instant: list[str],
    grammar: ASLGrammarEngine,
) -> tuple[list[dict[str, object]], str]:
    if len(partial) < 2 and len(instant) < 3:
        return [], "local"

    priority = AUTOCOMPLETE_PRIORITY.get(partial.strip().upper())
    priority_fallback = None
    if priority:
        priority_fallback = ["HELLO", "HELP", "HEAR"] if partial.strip().upper() == "HE" else priority[:3]

    if priority_fallback and not get_settings().groq_api_key:
        return (
            [
                {
                    "word": word.lower(),
                    "reasoning": "Ranked by common ASL phrase context.",
                }
                for word in priority_fallback
            ],
            "local",
        )

    settings = get_settings()
    if not settings.groq_api_key:
        return (
            [
                {
                    "word": word,
                    "reasoning": "Matched local ASL dictionary candidate.",
                }
                for word in instant[:3]
            ],
            "local",
        )

    grammar_prompt = (
        grammar.get_asl_grammar_prompt()
        if grammar.is_loaded
        else "Use ASL grammar and context to infer likely English words."
    )
    prompt = f"""{grammar_prompt}

Return the 3 best autocomplete suggestions for the partially fingerspelled word.

Return ONLY JSON in this exact shape:
[
  {{"word": "hello", "reasoning": "fits greeting context"}},
  {{"word": "help", "reasoning": "common ASL word starting with hel"}}
]

Partial word: {partial}
Sentence context: {context}
Tier 1 local candidates: {json.dumps(instant, ensure_ascii=False)}
"""

    try:
        client = AsyncGroq(api_key=settings.groq_api_key, timeout=0.7)
        completion = await asyncio.wait_for(
            client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=140,
                temperature=0.2,
            ),
            timeout=0.8,
        )
        content = completion.choices[0].message.content or "[]"
        parsed = json.loads(content[content.find("[") : content.rfind("]") + 1])
        if not isinstance(parsed, list):
            raise ValueError("Expected JSON array")
        results = []
        for item in parsed:
            if not isinstance(item, dict) or not item.get("word"):
                continue
            results.append(
                {
                    "word": str(item["word"]).strip().lower(),
                    "reasoning": str(item.get("reasoning") or "Selected by ASL grammar context."),
                }
            )
            if len(results) >= 3:
                break
        if results:
            return results, "ai"
        return (
            [
                {"word": word, "reasoning": "Selected from local dictionary fallback."}
                for word in instant[:3]
            ],
            "local",
        )
    except Exception:
        if priority_fallback:
            return (
                [
                    {
                        "word": word.lower(),
                        "reasoning": "Ranked by common ASL phrase context.",
                    }
                    for word in priority_fallback
                ],
                "local",
            )
        return (
            [
                {"word": word, "reasoning": "Selected from local dictionary fallback."}
                for word in instant[:3]
            ],
            "local",
        )


def _fallback_autocorrect(sentence: str) -> dict[str, object]:
    words = sentence.split()
    changes: list[str] = []
    corrected_words: list[str] = []

    for word in words:
        upper_word = word.upper()
        replacement = COMMON_CORRECTIONS.get(upper_word)
        if replacement:
            corrected_words.append(replacement.title())
            changes.append(f"{word}->{replacement.title()}")
        else:
            corrected_words.append(word.title() if word.isupper() else word)

    return {"corrected": " ".join(corrected_words), "changes": changes}


@router.post("/autocomplete")
@limiter.limit(AUTOCOMPLETE_RATE_LIMIT)
async def autocomplete(
    request: Request,
    payload: AutocompleteRequest,
    grammar: ASLGrammarEngine = Depends(get_asl_grammar),
) -> dict[str, object]:
    partial = payload.partial_word.strip().lower()
    context = payload.sentence_context.strip().lower()
    context_words = context.split()
    instant_candidates = _fallback_candidates(partial, context_words, 5, grammar)
    instant = [str(candidate["word"]).lower() for candidate in instant_candidates]

    smart_details: list[dict[str, object]] = []
    source = "local"
    if payload.mode == "smart":
        cache_key = (partial, context, payload.top_n)
        if cache_key in _autocomplete_cache:
            smart = _autocomplete_cache[cache_key]
            smart_details = [
                {"word": word, "reasoning": "Cached AI-enhanced suggestion."}
                for word in smart
            ]
            source = "ai"
        else:
            smart_details, source = await _smart_suggestions(partial, context, instant, grammar)
            smart = [str(item["word"]).lower() for item in smart_details[:3]]
            if source == "ai":
                _autocomplete_cache[cache_key] = smart
    else:
        smart = []

    return {
        "instant": instant,
        "smart": smart,
        "source": source if smart else "local",
        "dictionary_info": _dictionary_info(smart or instant, grammar),
        "reasoning": {
            str(item["word"]).lower(): item["reasoning"]
            for item in smart_details
            if item.get("word")
        },
    }


@router.get("/dictionary/lookup")
async def lookup_dictionary_word(
    word: str = Query(min_length=1),
    grammar: ASLGrammarEngine = Depends(get_asl_grammar),
) -> dict[str, object]:
    entry = grammar.get_dictionary_entry(word)
    if not entry:
        raise HTTPException(status_code=404, detail=f"No ASL dictionary entry for '{word}'")
    return entry


@router.get("/dictionary/browse")
async def browse_dictionary_words(
    category: str = Query(default="all"),
    limit: int = Query(default=120, ge=1, le=500),
    grammar: ASLGrammarEngine = Depends(get_asl_grammar),
) -> dict[str, object]:
    selected = category.strip().lower()
    words = []

    for primary, entry in sorted(grammar.vocabulary.items()):
        if selected != "all" and entry.get("category") != selected:
            continue
        words.append(
            {
                "word": primary,
                "category": entry.get("category", "other"),
                "common": bool(entry.get("common", False)),
            }
        )
        if len(words) >= limit:
            break

    return {"category": selected, "words": words}


@router.post("/autocorrect")
@limiter.limit(AUTOCORRECT_RATE_LIMIT)
async def autocorrect(request: Request, payload: AutocorrectRequest) -> dict[str, object]:
    sentence = payload.sentence.strip()

    if not sentence:
        return {"corrected": "", "changes": []}

    if sentence in _autocorrect_cache:
        return _autocorrect_cache[sentence]

    settings = get_settings()
    if not settings.groq_api_key:
        return _fallback_autocorrect(sentence)

    prompt = (
        "Fix any spelling errors in this ASL-translated text. "
        "It may be mid-sentence. Fix obvious errors only, preserve structure. "
        "Return JSON: {corrected: string, changes: string[]}\n\n"
        f"Text: {sentence}"
    )

    try:
        client = AsyncGroq(api_key=settings.groq_api_key, timeout=3.0)
        completion = await asyncio.wait_for(
            client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=120,
                temperature=0.1,
            ),
            timeout=3.0,
        )
        parsed = _extract_json_object(completion.choices[0].message.content or "{}")
        corrected = str(parsed.get("corrected") or sentence)
        changes = parsed.get("changes") if isinstance(parsed.get("changes"), list) else []
        response = {"corrected": corrected, "changes": [str(change) for change in changes]}
        _autocorrect_cache[sentence] = response
        return response
    except Exception:
        return _fallback_autocorrect(sentence)
