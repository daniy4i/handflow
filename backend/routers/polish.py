# Deliberately NOT using `from __future__ import annotations` here: slowapi's
# @limiter.limit(...) decorator wraps each endpoint via functools.wraps,
# and FastAPI resolves postponed (string) annotations using the wrapped
# function's __globals__ — which ends up pointing at slowapi's module, not
# this one, so it silently fails to find e.g. `PolishRequest` and treats
# the body model as a query parameter instead (breaks with a 422 "field
# required" on every rate-limited endpoint). All type hints below use
# PEP 585 generics (dict[str, Any], list[str], ...), which Python 3.9+
# supports natively without the future import — only PEP 604 `X | Y` union
# syntax would need it, and this file doesn't use that.
import asyncio
import json
import time
from typing import Any, Optional, Union

import anthropic
import google.generativeai as genai
import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from groq import AsyncGroq
from pydantic import BaseModel, Field

from config import get_asl_grammar, get_settings
from model.asl_grammar import ASLGrammarEngine
from rate_limit import limiter


router = APIRouter(tags=["polish"])

GROQ_MODEL = "llama-3.3-70b-versatile"
GEMINI_MODEL = "gemini-2.0-flash"
ANTHROPIC_MODEL = "claude-haiku-4-5"
PROVIDER_TIMEOUT_SECONDS = 15.0
OLLAMA_BASE_URL = "http://localhost:11434"
# "Polish" is a deliberate, one-shot user action (not per-keystroke).
# /polish/groq is the one with real financial exposure: it's the only
# endpoint that falls back to the project's own shared GROQ_API_KEY when no
# caller-supplied key is present (both the "default" and "bring your own
# key" frontend options route through this same endpoint, distinguished
# only by whether X-Groq-Key is set on the request — not by URL — so this
# single limit is the only lever that protects the shared key). Gemini and
# Anthropic always require the caller's own key (no shared-key fallback
# exists for them at all), so a request there never costs the project
# anything and can be rate-limited more loosely. Ollama is local-only and
# free to everyone, same tier as the BYOK cloud providers.
GROQ_RATE_LIMIT = "10/minute"
BYOK_RATE_LIMIT = "30/minute"
# Used only if the ASL vocabulary file failed to load (grammar.is_loaded is False),
# so get_asl_grammar_prompt()'s fuller rules aren't available. Leads with the same
# required persona sentence, condensed with the same grammar rules.
FALLBACK_SYSTEM_PROMPT = (
    "You are an ASL-to-English reconstruction assistant. Convert raw ASL gloss or "
    "ASL-order text into natural English. Preserve meaning. Do not add facts. Keep "
    "the sentence concise, clear, and readable. If input is incomplete, produce the "
    "most likely natural English version without overexplaining.\n\n"
    "Apply these ASL grammar rules: topic-comment structure (reorder to English "
    "subject-verb-object), time signs often come first (reconstruct tense from "
    "them), no articles (add a/an/the), no \"to be\" verbs (add is/am/are/was/were), "
    "WH-words often at the end (move to the front in English), negation with "
    "NOT/NONE (becomes don't/doesn't/isn't/no). Return ONLY the English sentence."
)
TIME_WORDS = {"YESTERDAY", "TODAY", "TOMORROW", "NOW", "BEFORE", "AFTER", "MORNING", "NIGHT"}
NEGATION_WORDS = {"NOT", "NONE", "NOTHING", "NO", "NEVER"}
WH_QUESTION_WORDS = {"WHAT", "WHO", "WHERE", "WHEN", "WHY", "HOW", "WHICH"}
GESTURE_MARKER = "🤟"


# A signed sentence is realistically a few dozen words at most — this cap
# is generous headroom, not a tight fit, and exists so a client can't send
# an arbitrarily large payload to an endpoint that (for the default
# provider) forwards it to a paid third-party API on HANDFLOW's own key.
MAX_TEXT_LENGTH = 2000
EXAMPLE_ASL_INPUTS = [
    "YESTERDAY I GO STORE BUY FOOD",
    "I NOT UNDERSTAND",
    "TOMORROW MEETING YOU COME?",
    "STORE WHERE?",
    "ME NAME DANIYAL",
    "THANK YOU HELP ME",
    "I FINISH WORK",
    "SHE NOT COME TODAY",
]


class PolishRequest(BaseModel):
    raw_text: str = Field(min_length=1, max_length=MAX_TEXT_LENGTH)


class OllamaPolishRequest(PolishRequest):
    model: str = Field(min_length=1, max_length=200)


def format_model_size(size_bytes: Optional[int]) -> str:
    if not size_bytes:
        return ""

    size = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} {unit}"
        size /= 1024

    return ""


def build_translation_context(raw_text: str, grammar: ASLGrammarEngine) -> str:
    known_words = grammar.extract_asl_words(raw_text)
    sign_notes = [
        f"- {item['word']} -> {item['sign']['primary']} "
        f"({item['sign']['category']}; synonyms: {', '.join(item['sign']['synonyms'][:6])})"
        for item in known_words
        if item["known"] and item["sign"]
    ]

    if not sign_notes:
        return f"Raw ASL text:\n{raw_text}"

    return (
        f"Raw ASL text:\n{raw_text}\n\n"
        "Known ASL dictionary mappings from this input:\n"
        f"{chr(10).join(sign_notes)}"
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def split_marked_asl_words(raw_text: str) -> tuple[list[str], list[str]]:
    tokens = raw_text.upper().split()
    cleaned_words: list[str] = []
    gesture_words: list[str] = []
    gesture_mode = False

    for token in tokens:
        if token == GESTURE_MARKER:
            gesture_mode = True
            continue

        cleaned = token.strip().strip(".,?!;:")
        if not cleaned:
            continue

        cleaned_words.append(cleaned)
        if gesture_mode:
            gesture_words.append(cleaned)
            gesture_mode = False

    return cleaned_words, gesture_words


def preprocess_asl_input(raw_text: str, grammar_engine: ASLGrammarEngine) -> dict[str, Any]:
    """
    Analyze raw ASL-order text before AI reconstruction.
    """
    words, gesture_words = split_marked_asl_words(raw_text)
    dictionary_hits = {
        word: _json_safe(grammar_engine.resolve_synonyms(word.lower()))
        for word in words
    }

    compounds: list[str] = []
    for size in (4, 3, 2):
        for index in range(0, max(len(words) - size + 1, 0)):
            phrase = " ".join(words[index : index + size]).lower()
            resolved = grammar_engine.resolve_synonyms(phrase)
            if resolved and resolved.get("compound"):
                compounds.append(phrase.upper())

    return {
        "raw": raw_text,
        "clean_words": words,
        "word_count": len(words),
        "has_gesture_words": bool(gesture_words),
        "gesture_detected_words": gesture_words,
        "has_time_word": any(word in TIME_WORDS for word in words),
        "time_words": [word for word in words if word in TIME_WORDS],
        "has_negation": any(word in NEGATION_WORDS for word in words),
        "negation_words": [word for word in words if word in NEGATION_WORDS],
        "ends_with_question": words[-1] in WH_QUESTION_WORDS if words else False,
        "question_word": words[-1] if words and words[-1] in WH_QUESTION_WORDS else None,
        "compound_candidates": sorted(set(compounds)),
        "dictionary_hits": dictionary_hits,
    }


def build_asl_polish_prompt(raw_text: str, grammar: ASLGrammarEngine) -> tuple[str, dict[str, Any]]:
    analysis = preprocess_asl_input(raw_text, grammar)
    prompt = (
        f"Raw ASL text: {raw_text}\n"
        f"Analysis: {json.dumps(analysis, indent=2, ensure_ascii=False)}\n\n"
        "The sentence may contain gesture-detected words marked with 🤟 and spelled words. "
        "Gesture-detected words are more likely to be correct than uncertain spelled words. "
        "Using the ASL grammar rules and the synonym information from the analysis, "
        "reconstruct this as natural English. Preserve only what was signed. Do not add names, "
        "locations, feelings, times, reasons, or facts that are not present in the input. "
        "If the input is incomplete, produce the shortest neutral English fragment that fits. "
        "Return ONLY the English sentence."
    )
    return prompt, analysis


def clean_polished_output(text: str, raw_text: str) -> str:
    """
    Keep provider output concise even if a model ignores the instruction and
    adds quotes, markdown, or a short explanation before/after the answer.
    """
    cleaned = text.strip() or raw_text.strip()
    cleaned = cleaned.strip("` \n\t")

    lower = cleaned.lower()
    for prefix in (
        "polished:",
        "english:",
        "translation:",
        "natural english:",
        "answer:",
    ):
        if lower.startswith(prefix):
            cleaned = cleaned[len(prefix) :].strip()
            lower = cleaned.lower()
            break

    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if len(lines) > 1:
        non_explanatory = [
            line
            for line in lines
            if not line.lower().startswith(("explanation:", "because ", "i "))
        ]
        cleaned = non_explanatory[0] if non_explanatory else lines[0]

    if (
        len(cleaned) >= 2
        and cleaned[0] == cleaned[-1]
        and cleaned[0] in {'"', "'"}
    ):
        cleaned = cleaned[1:-1].strip()

    return cleaned or raw_text.strip()


def local_asl_reconstruct(raw_text: str) -> str:
    normalized = " ".join(split_marked_asl_words(raw_text)[0])
    exact = {
        "I HAPPY": "I am happy.",
        "YESTERDAY I GO STORE BUY FOOD": "Yesterday I went to the store to buy food.",
        "YESTERDAY I GO STORE BUY FOOD FINISH": "Yesterday I went to the store and bought food.",
        "YOU NAME WHAT": "What is your name?",
        "I NOT UNDERSTAND": "I don't understand.",
        "APPLE I WANT": "I want an apple.",
        "TOMORROW I WORK FINISH": "Tomorrow I will be done with work.",
        "TOMORROW MEETING YOU COME": "Are you coming to the meeting tomorrow?",
        "STORE WHERE": "Where is the store?",
        "ME NAME DANIYAL": "My name is Daniyal.",
        "THANK YOU HELP ME": "Thank you for helping me.",
        "I FINISH WORK": "I finished work.",
        "SHE NOT COME TODAY": "She is not coming today.",
        "TOMORROW I GO SCHOOL LEARN": "Tomorrow I will go to school to learn.",
        "YOUR NAME WHAT": "What is your name?",
        "I LOVE YOU": "I love you.",
        "I LOVE YOU HELLO THANK YOU": "I love you. Hello. Thank you.",
        "GOOD": "Good.",
    }
    if normalized in exact:
        return exact[normalized]

    words = normalized.split()
    if not words:
        return raw_text

    if normalized.endswith("?"):
        normalized = normalized[:-1].strip()
        words = normalized.split()
        if normalized in exact:
            return exact[normalized]

    if words[-1] in WH_QUESTION_WORDS:
        question = words[-1].title()
        body = " ".join(words[:-1]).lower()
        if normalized == "YOU NAME WHAT":
            return "What is your name?"
        return f"{question} {body}?"

    if "NOT" in words:
        index = words.index("NOT")
        subject = " ".join(words[:index]).capitalize() or "It"
        verb = " ".join(words[index + 1 :]).lower()
        if subject.upper() == "I":
            return f"I don't {verb}."
        return f"{subject} doesn't {verb}."

    if len(words) == 2 and words[0] in {"I", "YOU", "HE", "SHE", "WE", "THEY"}:
        be_verb = {
            "I": "am",
            "YOU": "are",
            "HE": "is",
            "SHE": "is",
            "WE": "are",
            "THEY": "are",
        }[words[0]]
        return f"{words[0].capitalize()} {be_verb} {words[1].lower()}."

    if len(words) >= 3 and words[-2:] == ["I", "WANT"]:
        topic = " ".join(words[:-2]).lower()
        article = "an" if topic[:1] in {"a", "e", "i", "o", "u"} else "a"
        return f"I want {article} {topic}."

    return normalized.capitalize()


def redact_secret(text: str, *secrets: Optional[str]) -> str:
    """
    Removes any occurrence of the given secret(s) from an error message
    before it's returned in a client-facing response. Provider SDKs are not
    generally expected to embed the API key in exception text, but for the
    default-tier Groq calls that key is HANDFLOW's own shared secret (not
    something the caller supplied) — if a future SDK version or an
    unexpected error path ever did echo it back, every anonymous user of
    the default provider would otherwise see it. This runs unconditionally,
    not just on suspicion of a leak, since the cost of checking is trivial.
    """
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[redacted]")
    return text


def estimate_quality(raw_text: str, polished_text: str, had_error: bool) -> dict[str, Any]:
    """
    Heuristic quality estimate for a polish result.

    This is NOT a model-reported confidence score — none of Groq, Gemini,
    Anthropic, or Ollama expose one for text generation. It's a coarse signal
    derived from whether the call succeeded and whether the output looks like
    a real reconstruction rather than a truncated or unchanged passthrough.
    Labeled "heuristic" throughout so callers don't mistake it for a metric
    the model itself produced.
    """
    if had_error:
        return {"score": 0.3, "label": "low", "basis": "heuristic"}

    raw_normalized = raw_text.strip().lower()
    polished_normalized = polished_text.strip().lower()

    if not polished_normalized:
        return {"score": 0.2, "label": "low", "basis": "heuristic"}

    if polished_normalized == raw_normalized:
        return {"score": 0.5, "label": "medium", "basis": "heuristic"}

    if len(polished_normalized) < len(raw_normalized) * 0.4:
        return {"score": 0.45, "label": "medium", "basis": "heuristic"}

    return {"score": 0.9, "label": "high", "basis": "heuristic"}


@router.post("/polish/groq", response_model=None)
@limiter.limit(GROQ_RATE_LIMIT)
async def polish_with_groq(
    request: Request,
    payload: PolishRequest,
    x_groq_key: Optional[str] = Header(default=None, alias="X-Groq-Key"),
    grammar: ASLGrammarEngine = Depends(get_asl_grammar),
):
    # No return-type annotation and response_model=None above: this
    # endpoint can return either a plain dict (FastAPI serializes it
    # normally) or a raw JSONResponse (the 503 case below) — FastAPI can't
    # build a Pydantic response model from a Union that includes a Response
    # subclass, so response-model generation has to be disabled explicitly
    # rather than typed around.
    raw_text = payload.raw_text.strip()
    settings = get_settings()
    api_key = x_groq_key or settings.groq_api_key

    if not api_key:
        # Structurally impossible to serve, not a transient provider
        # failure — no shared key configured on the server, and this
        # caller didn't bring their own. Fails clearly and immediately
        # instead of falling through to the local-heuristic degraded path
        # below, which is reserved for "we had a key and still failed"
        # (invalid key, provider outage, timeout — see the except block).
        # Uses an "error" key rather than this API's usual {"detail": ...}
        # shape deliberately, per this endpoint's documented contract.
        return JSONResponse(
            status_code=503,
            content={
                "error": "Default polish unavailable — configure GROQ_API_KEY or provide your own key"
            },
        )

    start = time.perf_counter()
    system_prompt = (
        grammar.get_asl_grammar_prompt()
        if grammar.is_loaded
        else FALLBACK_SYSTEM_PROMPT
    )
    system_prompt = (
        f"{system_prompt}\n\n"
        "Input may mark gesture-detected words with 🤟. Treat those marked words as higher-confidence "
        "recognized signs, and use them carefully when reconstructing natural English."
    )
    user_prompt, analysis = build_asl_polish_prompt(raw_text, grammar)

    try:
        client = AsyncGroq(api_key=api_key, timeout=PROVIDER_TIMEOUT_SECONDS)
        completion = await client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=300,
            temperature=0.3,
        )
        polished = clean_polished_output(completion.choices[0].message.content or raw_text, raw_text)

        return {
            "polished": polished,
            "provider": "groq",
            "model": GROQ_MODEL,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            "analysis": analysis,
            "quality_estimate": estimate_quality(raw_text, polished, had_error=False),
        }
    except Exception as exc:
        fallback = local_asl_reconstruct(raw_text)
        return {
            "polished": fallback,
            "provider": "groq",
            "model": GROQ_MODEL,
            "error": redact_secret(str(exc), api_key),
            "analysis": analysis,
            "quality_estimate": estimate_quality(raw_text, fallback, had_error=True),
        }


@router.post("/polish/gemini")
@limiter.limit(BYOK_RATE_LIMIT)
async def polish_with_gemini(
    request: Request,
    payload: PolishRequest,
    x_gemini_key: Optional[str] = Header(default=None, alias="X-Gemini-Key"),
    grammar: ASLGrammarEngine = Depends(get_asl_grammar),
) -> dict[str, Any]:
    raw_text = payload.raw_text.strip()
    start = time.perf_counter()
    system_prompt = (
        grammar.get_asl_grammar_prompt()
        if grammar.is_loaded
        else FALLBACK_SYSTEM_PROMPT
    )

    if not x_gemini_key:
        raise HTTPException(
            status_code=400,
            detail="X-Gemini-Key header is required",
        )

    try:
        genai.configure(api_key=x_gemini_key)
        model = genai.GenerativeModel(GEMINI_MODEL)
        prompt = f"{system_prompt}\n\n{build_translation_context(raw_text, grammar)}"
        response = await asyncio.wait_for(
            asyncio.to_thread(
                model.generate_content,
                prompt,
                request_options={"timeout": PROVIDER_TIMEOUT_SECONDS},
            ),
            timeout=PROVIDER_TIMEOUT_SECONDS,
        )
        polished = clean_polished_output(response.text or raw_text, raw_text)

        return {
            "polished": polished,
            "provider": "gemini",
            "model": GEMINI_MODEL,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            "quality_estimate": estimate_quality(raw_text, polished, had_error=False),
        }
    except Exception as exc:
        fallback = local_asl_reconstruct(raw_text)
        return {
            "polished": fallback,
            "provider": "gemini",
            "model": GEMINI_MODEL,
            "error": redact_secret(str(exc), x_gemini_key),
            "quality_estimate": estimate_quality(raw_text, fallback, had_error=True),
        }


@router.post("/polish/anthropic")
@limiter.limit(BYOK_RATE_LIMIT)
async def polish_with_anthropic(
    request: Request,
    payload: PolishRequest,
    x_anthropic_key: Optional[str] = Header(default=None, alias="X-Anthropic-Key"),
    grammar: ASLGrammarEngine = Depends(get_asl_grammar),
) -> dict[str, Any]:
    raw_text = payload.raw_text.strip()
    start = time.perf_counter()
    system_prompt = (
        grammar.get_asl_grammar_prompt()
        if grammar.is_loaded
        else FALLBACK_SYSTEM_PROMPT
    )

    if not x_anthropic_key:
        raise HTTPException(
            status_code=400,
            detail="X-Anthropic-Key header is required",
        )

    try:
        client = anthropic.AsyncAnthropic(
            api_key=x_anthropic_key,
            timeout=PROVIDER_TIMEOUT_SECONDS,
        )
        message = await asyncio.wait_for(
            client.messages.create(
                model=ANTHROPIC_MODEL,
                max_tokens=300,
                system=system_prompt,
                messages=[{"role": "user", "content": build_translation_context(raw_text, grammar)}],
            ),
            timeout=PROVIDER_TIMEOUT_SECONDS,
        )
        polished_parts = [
            content.text
            for content in message.content
            if getattr(content, "type", None) == "text" and getattr(content, "text", None)
        ]
        polished = clean_polished_output("".join(polished_parts) or raw_text, raw_text)

        return {
            "polished": polished,
            "provider": "anthropic",
            "model": ANTHROPIC_MODEL,
            "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            "quality_estimate": estimate_quality(raw_text, polished, had_error=False),
        }
    except Exception as exc:
        fallback = local_asl_reconstruct(raw_text)
        return {
            "polished": fallback,
            "provider": "anthropic",
            "model": ANTHROPIC_MODEL,
            "error": redact_secret(str(exc), x_anthropic_key),
            "quality_estimate": estimate_quality(raw_text, fallback, had_error=True),
        }


@router.get("/ollama/status")
async def get_ollama_status() -> dict[str, Union[bool, list[dict[str, str]]]]:
    # In production, Railway cannot reach a user's local Ollama at localhost.
    # The browser should call http://localhost:11434 directly from the user's machine.
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            response = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            response.raise_for_status()
            data = response.json()
    except Exception:
        return {"running": False, "models": []}

    models = [
        {
            "name": model.get("name", ""),
            "size": format_model_size(model.get("size")),
            "modified": model.get("modified_at", ""),
        }
        for model in data.get("models", [])
    ]

    return {"running": True, "models": models}


@router.post("/polish/ollama")
@limiter.limit(BYOK_RATE_LIMIT)
async def polish_with_ollama(
    request: Request,
    payload: OllamaPolishRequest,
    grammar: ASLGrammarEngine = Depends(get_asl_grammar),
) -> dict[str, Any]:
    # This backend proxy is useful for local development only. Deployed backends
    # cannot access the user's localhost; the frontend should call Ollama directly.
    raw_text = payload.raw_text.strip()
    start = time.perf_counter()
    system_prompt = (
        grammar.get_asl_grammar_prompt()
        if grammar.is_loaded
        else FALLBACK_SYSTEM_PROMPT
    )
    prompt = f"{system_prompt}\n\n{build_translation_context(raw_text, grammar)}"

    try:
        async with httpx.AsyncClient(timeout=PROVIDER_TIMEOUT_SECONDS) as client:
            response = await client.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json={
                    "model": payload.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.3,
                        "num_predict": 200,
                    },
                },
            )
    except httpx.RequestError:
        raise HTTPException(
            status_code=503,
            detail="Ollama not detected. Install from ollama.ai",
        )

    if response.status_code in {404, 503}:
        raise HTTPException(
            status_code=503,
            detail="Ollama not detected. Install from ollama.ai",
        )

    try:
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        fallback = local_asl_reconstruct(raw_text)
        return {
            "polished": fallback,
            "provider": "ollama",
            "model": payload.model,
            "error": str(exc),
            "quality_estimate": estimate_quality(raw_text, fallback, had_error=True),
        }

    polished = clean_polished_output(data.get("response") or raw_text, raw_text)

    return {
        "polished": polished,
        "provider": "ollama",
        "model": payload.model,
        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
        "quality_estimate": estimate_quality(raw_text, polished, had_error=False),
    }
