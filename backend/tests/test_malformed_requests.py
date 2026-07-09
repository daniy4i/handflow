"""
Malformed-request regression tests for REST endpoints that are easy to
break with frontend changes. These are intentionally schema/guardrail
tests, not broad endpoint coverage.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_polish_rejects_empty_raw_text():
    response = client.post("/api/polish/groq", json={"raw_text": ""})

    assert response.status_code == 422


def test_polish_rejects_missing_body():
    response = client.post("/api/polish/groq")

    assert response.status_code == 422


def test_autocomplete_rejects_unknown_mode():
    response = client.post(
        "/api/autocomplete",
        json={"partial_word": "HE", "sentence_context": "", "mode": "turbo"},
    )

    assert response.status_code == 422


def test_autocomplete_rejects_out_of_range_top_n():
    response = client.post(
        "/api/autocomplete",
        json={"partial_word": "HE", "sentence_context": "", "mode": "fast", "top_n": 99},
    )

    assert response.status_code == 422


def test_sentence_suggest_rejects_too_many_words():
    response = client.post(
        "/api/sentence/suggest",
        json={"current_words": ["HELLO"] * 51, "partial_word": "D"},
    )

    assert response.status_code == 422


def test_sentence_complete_requires_three_words_before_interpreting():
    response = client.post(
        "/api/sentence/complete",
        json={"partial_sentence": ["HELLO", "YOU"], "word_sources": ["spelled", "spelled"]},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["makes_sense"] is False
    assert body["reason"] == "Sign at least 3 words first"


def test_sentence_complete_rejects_all_gesture_noise_as_uninterpretable():
    response = client.post(
        "/api/sentence/complete",
        json={
            "partial_sentence": ["STOP", "GOOD", "BAD"],
            "word_sources": ["gesture", "gesture", "gesture"],
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["makes_sense"] is False
    assert body["reason"] == "Mix spelling and gestures for better results"
