"""Shared JSON-extraction helpers for parsing LLM responses that wrap a
JSON array in surrounding prose (used by both autocomplete.py and
sentence_ai.py to pull suggestions out of a Groq completion)."""
from __future__ import annotations

import json


def _extract_json_array(text: str) -> list[str]:
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1:
        return []

    parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, list):
        return []

    return [str(item).strip().upper() for item in parsed if isinstance(item, str)]
