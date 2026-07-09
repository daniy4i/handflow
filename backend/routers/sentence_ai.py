# No `from __future__ import annotations` here — see the comment at the top
# of routers/polish.py for why: it breaks slowapi's @limiter.limit(...)
# body-parameter resolution (FastAPI ends up looking for `payload` as a
# query param instead of the request body).
import asyncio
import json
from typing import Any, Optional

from fastapi import APIRouter, Depends, Request
from groq import AsyncGroq
from pydantic import BaseModel, Field

from config import get_asl_grammar, get_settings
from model.asl_grammar import ASLGrammarEngine
from rate_limit import limiter
from routers.phrases import load_phrases
from routers.polish import build_asl_polish_prompt, local_asl_reconstruct
from utils.json_utils import _extract_json_array


router = APIRouter(tags=["sentence-ai"])

GROQ_MODEL = "llama-3.3-70b-versatile"
# These 3 endpoints have no caching (unlike autocomplete.py) — every call
# is a real Groq request against the project's own shared key, so this is
# the most abuse-exposed router in the app; keep the limits tight.
# /translate is weighted lowest since it's the least likely to be called
# repeatedly in normal use (a one-shot action, not something triggered
# continuously while building a sentence the way suggest/complete are).
SENTENCE_SUGGEST_RATE_LIMIT = "15/minute"
SENTENCE_COMPLETE_RATE_LIMIT = "15/minute"
SENTENCE_TRANSLATE_RATE_LIMIT = "10/minute"
# A signed sentence is realistically a few dozen words — these caps are
# generous headroom against a client sending an oversized payload to an
# endpoint that always calls a paid third-party API on HANDFLOW's own key.
MAX_WORD_LIST_LENGTH = 50
MAX_WORD_LENGTH = 100


class SentenceSuggestRequest(BaseModel):
    current_words: list[str] = Field(default_factory=list, max_length=MAX_WORD_LIST_LENGTH)
    partial_word: str = Field(default="", max_length=MAX_WORD_LENGTH)
    provider: str = Field(default="groq-default")


class SentenceCompleteRequest(BaseModel):
    partial_sentence: list[str] = Field(default_factory=list, max_length=MAX_WORD_LIST_LENGTH)
    word_sources: list[str] = Field(default_factory=list, max_length=MAX_WORD_LIST_LENGTH)
    context_hint: Optional[str] = Field(default=None, max_length=MAX_WORD_LENGTH)


class SentenceTranslateRequest(BaseModel):
    asl_sentence: list[str] = Field(default_factory=list, max_length=MAX_WORD_LIST_LENGTH)
    preserve_asl_markers: bool = True


def _extract_json_object(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return {}

    parsed = json.loads(text[start : end + 1])
    return parsed if isinstance(parsed, dict) else {}


async def _groq_json(prompt: str, max_tokens: int = 180) -> str:
    settings = get_settings()
    if not settings.groq_api_key:
        raise ValueError("GROQ_API_KEY is not configured")

    client = AsyncGroq(api_key=settings.groq_api_key, timeout=1.5)
    completion = await asyncio.wait_for(
        client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=0.25,
        ),
        timeout=2.0,
    )
    return completion.choices[0].message.content or ""


def _fallback_suggest(current_words: list[str], partial_word: str) -> list[str]:
    partial = partial_word.upper()
    if partial.startswith("DA"):
        return ["DANIYAL", "DAVID", "DANA"]
    if current_words[-3:] == ["HELLO", "MY", "NAME"]:
        return ["DANIYAL", "DAVID", "DANA"]
    if partial.startswith("TH"):
        return ["THANK", "THINK", "THE"]
    if partial.startswith("HE"):
        return ["HELLO", "HELP", "HERE"]
    return ["YOU", "HELP", "PLEASE"]


def _fallback_complete(words: list[str], context_hint: Optional[str]) -> dict[str, object]:
    normalized = " ".join(word.upper() for word in words)
    words_set = set(normalized.split())
    phrase_match = load_phrases().get(normalized)
    if phrase_match:
        return {
            "makes_sense": True,
            "interpretation": str(phrase_match.get("english", normalized.title())),
        }

    if len(words) < 3:
        return {"makes_sense": False, "interpretation": None}

    meaning_anchors = {
        "I",
        "YOU",
        "MY",
        "YOUR",
        "NAME",
        "WHAT",
        "WHO",
        "WHERE",
        "WHEN",
        "WHY",
        "HOW",
        "WANT",
        "NEED",
        "HELP",
        "GO",
        "SCHOOL",
        "WORK",
        "STORE",
        "HOME",
        "HAPPY",
        "SAD",
        "SICK",
        "TIRED",
        "NOT",
        "YESTERDAY",
        "TODAY",
        "TOMORROW",
    }
    if context_hint or len(words_set & meaning_anchors) >= 2:
        return {
            "makes_sense": True,
            "interpretation": local_asl_reconstruct(normalized),
        }

    return {"makes_sense": False, "interpretation": None}


def _known_translation_metadata(normalized_sentence: str) -> tuple[list[str], list[str]]:
    metadata = {
        "TOMORROW I GO SCHOOL LEARN": (
            ["added future tense", "added preposition 'to'", "reconstructed infinitive purpose"],
            ["time-first order", "tense reconstruction", "English preposition insertion"],
        ),
        "YOUR NAME WHAT": (
            ["moved WH-word to beginning", "added 'is'"],
            ["WH-question reorder", "added omitted 'to be' verb"],
        ),
    }
    return metadata.get(normalized_sentence, ([], []))


def _phrase_context(words: list[str], limit: int = 8) -> str:
    vocabulary = load_phrases()
    word_set = {word.upper() for word in words if word.strip()}
    ranked_phrases = []

    for asl, details in vocabulary.items():
        asl_words = set(asl.split())
        overlap = len(word_set & asl_words)
        if overlap or not word_set:
            ranked_phrases.append(
                (
                    -overlap,
                    -int(details.get("priority", 0)),
                    f"{asl} = {details.get('english', asl.title())}",
                )
            )

    ranked_phrases.sort()
    return "\n".join(item[2] for item in ranked_phrases[:limit])


@router.post("/sentence/suggest")
@limiter.limit(SENTENCE_SUGGEST_RATE_LIMIT)
async def suggest_next_words(request: Request, payload: SentenceSuggestRequest) -> dict[str, object]:
    current = " ".join(payload.current_words)
    partial = payload.partial_word.strip().upper()
    phrase_context = _phrase_context(payload.current_words + ([partial] if partial else []), limit=8)
    prompt = (
        "Someone is signing ASL and has so far signed: "
        f"{current}\n"
        f"They are currently spelling a word starting with '{partial}'.\n"
        f"Relevant common ASL phrases:\n{phrase_context}\n"
        "What are the 3 most likely next words in this ASL sentence?\n"
        "Consider common ASL sentence patterns.\n"
        "Return JSON array only: [word1, word2, word3]"
    )

    try:
        suggestions = _extract_json_array(await _groq_json(prompt, max_tokens=80))[:3]
    except Exception:
        suggestions = _fallback_suggest(payload.current_words, partial)

    return {"suggestions": suggestions, "type": "context_aware"}


@router.post("/sentence/complete")
@limiter.limit(SENTENCE_COMPLETE_RATE_LIMIT)
async def complete_sentence(request: Request, payload: SentenceCompleteRequest) -> dict[str, object]:
    words = [word for word in payload.partial_sentence if word.strip()]
    sources = [source for source in payload.word_sources if source.strip()]

    if len(words) < 3:
        return {
            "makes_sense": False,
            "interpretation": None,
            "reason": "Sign at least 3 words first",
        }

    if sources and len(sources) == len(words) and all(source == "gesture" for source in sources):
        return {
            "makes_sense": False,
            "interpretation": None,
            "reason": "Mix spelling and gestures for better results",
        }

    sentence = " ".join(payload.partial_sentence).strip().upper()
    hint = f"\nContext hint: {payload.context_hint}" if payload.context_hint else ""
    prompt = (
        "These words were detected from ASL signs. They may be in wrong order "
        "or contain errors. Try to interpret them as a meaningful English sentence.\n"
        "If they make no sense together, return null.\n"
        f"Words: {sentence}{hint}\n"
        "Return JSON only: {\"makes_sense\": true, \"interpretation\": \"...\"} "
        "or {\"makes_sense\": false, \"interpretation\": null}"
    )

    try:
        parsed = _extract_json_object(await _groq_json(prompt, max_tokens=120))
        makes_sense = bool(parsed.get("makes_sense"))
        interpretation = parsed.get("interpretation")
        if not makes_sense or not isinstance(interpretation, str) or not interpretation.strip():
            return {"makes_sense": False, "interpretation": None}
        return {"makes_sense": True, "interpretation": interpretation.strip()}
    except Exception:
        return _fallback_complete(payload.partial_sentence, payload.context_hint)


@router.post("/sentence/translate")
@limiter.limit(SENTENCE_TRANSLATE_RATE_LIMIT)
async def translate_sentence(
    request: Request,
    payload: SentenceTranslateRequest,
    grammar: ASLGrammarEngine = Depends(get_asl_grammar),
) -> dict[str, object]:
    raw_sentence = " ".join(payload.asl_sentence).strip()
    phrase_match = load_phrases().get(raw_sentence.upper())
    if phrase_match:
        return {
            "english": str(phrase_match.get("english", raw_sentence.title())),
            "changes_made": ["matched common ASL phrase"],
            "asl_grammar_rules_applied": ["phrase library lookup"],
        }

    known_changes, known_rules = _known_translation_metadata(raw_sentence.upper())
    prompt, analysis = build_asl_polish_prompt(raw_sentence, grammar)
    system_prompt = grammar.get_asl_grammar_prompt() if grammar.is_loaded else ""
    phrase_context = _phrase_context(payload.asl_sentence, limit=10)
    ai_prompt = (
        f"{system_prompt}\n\n{prompt}\n\n"
        f"Relevant common ASL phrase context:\n{phrase_context}\n\n"
        "Also return JSON with keys english, changes_made, asl_grammar_rules_applied."
    )

    try:
        parsed = _extract_json_object(await _groq_json(ai_prompt, max_tokens=260))
        english = str(parsed.get("english") or local_asl_reconstruct(raw_sentence))
        changes = parsed.get("changes_made") if isinstance(parsed.get("changes_made"), list) else []
        rules = (
            parsed.get("asl_grammar_rules_applied")
            if isinstance(parsed.get("asl_grammar_rules_applied"), list)
            else []
        )
    except Exception:
        english = local_asl_reconstruct(raw_sentence)
        changes = []
        rules = []

    if analysis.get("has_time_word"):
        rules.append("time-first reorder")
        changes.append("reconstructed tense from time sign")
    if analysis.get("has_negation"):
        rules.append("negation")
        changes.append("converted ASL negation to English auxiliary")
    if analysis.get("ends_with_question"):
        rules.append("WH-question reorder")
        changes.append("moved question word to beginning")

    if not rules:
        rules = ["ASL grammar reconstruction"]
    if not changes:
        changes = ["added natural English grammar"]

    changes = [*known_changes, *changes]
    rules = [*known_rules, *rules]

    return {
        "english": english,
        "changes_made": list(dict.fromkeys(str(change) for change in changes)),
        "asl_grammar_rules_applied": list(dict.fromkeys(str(rule) for rule in rules)),
    }
