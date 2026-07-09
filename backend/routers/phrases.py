from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query

router = APIRouter(tags=["phrases"])

PHRASES_PATH = Path(__file__).resolve().parents[1] / "data" / "asl_phrases.json"


@lru_cache(maxsize=1)
def load_phrases() -> dict[str, dict[str, Any]]:
    with PHRASES_PATH.open("r", encoding="utf-8") as phrase_file:
        data = json.load(phrase_file)
    return {str(asl).upper(): details for asl, details in data.items()}


def phrase_payload(asl: str, details: dict[str, Any]) -> dict[str, Any]:
    return {
        "asl": asl,
        "english": details.get("english", asl.title()),
        "category": details.get("category", "general"),
        "emoji": details.get("emoji", "🤟"),
        "priority": int(details.get("priority", 0)),
    }


@router.get("/phrases")
async def list_phrases(
    category: str = Query("all", description="Phrase category, or all"),
) -> dict[str, Any]:
    phrases = [
        phrase_payload(asl, details)
        for asl, details in load_phrases().items()
        if category == "all" or details.get("category") == category
    ]
    phrases.sort(key=lambda item: (-item["priority"], item["asl"]))
    return {
        "category": category,
        "count": len(phrases),
        "phrases": phrases,
    }
