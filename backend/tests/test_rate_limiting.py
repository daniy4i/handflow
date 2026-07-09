"""
Tests that the AI-calling endpoints actually enforce their configured
rate limits (see rate_limit.py and each router's *_RATE_LIMIT constant).
These are the most abuse-exposed endpoints in the app — they call a paid
third-party API with, for the default tier, the project's own shared key.

Uses /sentence/complete with fewer than 3 words, which returns immediately
without calling Groq at all (routers/sentence_ai.py's own short-circuit),
so the test is fast and deterministic regardless of network/API-key state.
"""
from __future__ import annotations

from fastapi.testclient import TestClient

from main import app
from routers.sentence_ai import SENTENCE_COMPLETE_RATE_LIMIT

client = TestClient(app)


def _rate_limit_count() -> int:
    return int(SENTENCE_COMPLETE_RATE_LIMIT.split("/")[0])


def test_requests_within_the_limit_all_succeed():
    limit = _rate_limit_count()

    for _ in range(limit):
        response = client.post("/api/sentence/complete", json={"partial_sentence": ["A", "B"]})
        assert response.status_code == 200


def test_requests_beyond_the_limit_are_rejected_with_429():
    limit = _rate_limit_count()

    for _ in range(limit):
        client.post("/api/sentence/complete", json={"partial_sentence": ["A", "B"]})

    response = client.post("/api/sentence/complete", json={"partial_sentence": ["A", "B"]})

    assert response.status_code == 429


def test_rate_limit_response_does_not_leak_internal_details():
    limit = _rate_limit_count()

    for _ in range(limit):
        client.post("/api/sentence/complete", json={"partial_sentence": ["A", "B"]})

    response = client.post("/api/sentence/complete", json={"partial_sentence": ["A", "B"]})

    body = response.text
    assert ".py" not in body
    assert "Traceback" not in body


def test_different_endpoints_have_independent_limits():
    # Exhaust /sentence/complete's limit...
    limit = _rate_limit_count()
    for _ in range(limit):
        client.post("/api/sentence/complete", json={"partial_sentence": ["A", "B"]})
    exhausted_response = client.post("/api/sentence/complete", json={"partial_sentence": ["A", "B"]})
    assert exhausted_response.status_code == 429

    # ...a completely different endpoint must be unaffected.
    other_response = client.post(
        "/api/sentence/suggest", json={"current_words": ["HELLO"], "partial_word": "TH"}
    )
    assert other_response.status_code == 200


# ---------------------------------------------------------------------------
# Tiered polish.py limits: /polish/groq (falls back to the project's own
# shared key — real financial exposure) is deliberately tighter than the
# BYOK-only providers (never touch the shared key, so a request there never
# costs the project anything). Automates the exact manual check of "15
# rapid requests to /api/polish/groq, 11+ should 429" from a real terminal
# session, so it can't silently regress.
# ---------------------------------------------------------------------------


def test_polish_groq_rejects_the_11th_rapid_request(monkeypatch):
    from routers import polish

    # No key at all -> every request 503s instantly (see test_polish.py) —
    # fast and deterministic, and still exercises the real rate limiter,
    # since the 503 path is behind @limiter.limit like everything else.
    monkeypatch.setattr(polish, "get_settings", lambda: type("S", (), {"groq_api_key": None})())

    limit = int(polish.GROQ_RATE_LIMIT.split("/")[0])
    assert limit == 10

    responses = [client.post("/api/polish/groq", json={"raw_text": "HELLO"}) for _ in range(15)]

    allowed = [r for r in responses[:limit] if r.status_code == 429]
    assert allowed == [], "no request within the limit should be rate-limited"

    for index, response in enumerate(responses[limit:], start=limit + 1):
        assert response.status_code == 429, (
            f"request #{index} should have been rate-limited (limit is {limit}/minute)"
        )


def test_polish_groq_and_polish_gemini_have_independent_tiers(monkeypatch):
    from routers import polish

    groq_limit = int(polish.GROQ_RATE_LIMIT.split("/")[0])
    gemini_limit = int(polish.BYOK_RATE_LIMIT.split("/")[0])
    assert groq_limit < gemini_limit, "the shared-key endpoint must be the tighter limit"

    for _ in range(groq_limit):
        client.post("/api/polish/groq", json={"raw_text": "HELLO"})
    exhausted = client.post("/api/polish/groq", json={"raw_text": "HELLO"})
    assert exhausted.status_code == 429

    # Gemini's own, independent limit must be untouched by exhausting Groq's.
    # Mocked (not a real network call) purely for test speed/determinism —
    # what's under test here is the rate limiter, not the Gemini SDK.
    def raise_configure(**kwargs):
        raise RuntimeError("not a real call")

    monkeypatch.setattr(polish.genai, "configure", raise_configure)

    gemini_response = client.post(
        "/api/polish/gemini",
        json={"raw_text": "HELLO"},
        headers={"X-Gemini-Key": "test-key"},
    )
    assert gemini_response.status_code != 429
