"""
Tests for the AI polish endpoints (routers/polish.py): provider routing
(each endpoint uses its documented model and requires the right credentials)
and fallback behavior (a failed provider call degrades gracefully to the
local heuristic reconstruction instead of erroring out).

External providers (Groq/Gemini/Anthropic/Ollama) are never called for
real — their SDK clients / HTTP client are monkeypatched.
"""
from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from main import app
from routers import polish

client = TestClient(app)


@pytest.fixture(autouse=True)
def _clear_settings_cache():
    from config import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


# ---------------------------------------------------------------------------
# estimate_quality: pure heuristic, no network involved
# ---------------------------------------------------------------------------


def test_quality_estimate_is_low_on_error():
    result = polish.estimate_quality("I NOT UNDERSTAND", "I don't understand.", had_error=True)
    assert result["label"] == "low"
    assert result["basis"] == "heuristic"


def test_quality_estimate_is_medium_for_unchanged_passthrough():
    result = polish.estimate_quality("hello there", "hello there", had_error=False)
    assert result["label"] == "medium"


def test_quality_estimate_is_medium_for_suspiciously_short_output():
    result = polish.estimate_quality("YESTERDAY I GO STORE BUY FOOD", "Yes.", had_error=False)
    assert result["label"] == "medium"


def test_quality_estimate_is_high_for_a_real_reconstruction():
    result = polish.estimate_quality(
        "YESTERDAY I GO STORE BUY FOOD",
        "Yesterday I went to the store to buy food.",
        had_error=False,
    )
    assert result["label"] == "high"


@pytest.mark.parametrize(
    ("raw_text", "expected"),
    [
        ("YESTERDAY I GO STORE BUY FOOD", "Yesterday I went to the store to buy food."),
        ("I NOT UNDERSTAND", "I don't understand."),
        ("TOMORROW MEETING YOU COME?", "Are you coming to the meeting tomorrow?"),
        ("STORE WHERE?", "Where is the store?"),
        ("ME NAME DANIYAL", "My name is Daniyal."),
        ("THANK YOU HELP ME", "Thank you for helping me."),
        ("I FINISH WORK", "I finished work."),
        ("SHE NOT COME TODAY", "She is not coming today."),
    ],
)
def test_local_reconstruction_covers_documented_asl_examples(raw_text, expected):
    assert polish.local_asl_reconstruct(raw_text) == expected


def test_clean_polished_output_strips_explanations_and_quotes():
    raw_text = "I NOT UNDERSTAND"

    cleaned = polish.clean_polished_output(
        'English: "I don\'t understand."\nExplanation: added do-support for negation.',
        raw_text,
    )

    assert cleaned == "I don't understand."


# ---------------------------------------------------------------------------
# System prompt: must use the required persona + explain ASL grammar
# ---------------------------------------------------------------------------


def test_system_prompt_uses_required_persona_and_explains_asl_grammar():
    from config import get_asl_grammar_engine

    prompt = get_asl_grammar_engine().get_asl_grammar_prompt()

    assert prompt.startswith("You are an ASL-to-English reconstruction assistant.")
    assert "Do not add facts" in prompt
    for concept in [
        "topic-comment",
        "time signs",
        "no articles",
        '"to be" verbs',
        "WH-words",
        "NOT/NONE",
    ]:
        assert concept.lower() in prompt.lower(), f"missing grammar concept: {concept}"


# ---------------------------------------------------------------------------
# Groq: default key from settings, or fall back to local reconstruction
# ---------------------------------------------------------------------------


def test_oversized_raw_text_is_rejected_before_calling_any_provider():
    # Guards against a client sending an arbitrarily large payload to an
    # endpoint that (for the default provider) forwards it to a paid
    # third-party API on HANDFLOW's own shared key.
    oversized_text = "A" * (polish.MAX_TEXT_LENGTH + 1)

    response = client.post("/api/polish/groq", json={"raw_text": oversized_text})

    assert response.status_code == 422


def test_groq_without_any_key_returns_503_not_a_fallback(monkeypatch):
    # No shared server key AND no caller-supplied X-Groq-Key: structurally
    # impossible to serve, so this fails clearly and immediately rather
    # than falling through to the crude local-heuristic reconstruction —
    # that fallback is reserved for "we had a key and the call still
    # failed" (see test_groq_provider_failure_falls_back_to_local_reconstruction).
    monkeypatch.setattr(polish, "get_settings", lambda: type("S", (), {"groq_api_key": None})())

    response = client.post("/api/polish/groq", json={"raw_text": "I NOT UNDERSTAND"})

    assert response.status_code == 503
    data = response.json()
    assert data["error"] == (
        "Default polish unavailable — configure GROQ_API_KEY or provide your own key"
    )
    # This endpoint's 503 deliberately uses "error", not this API's usual
    # {"detail": ...} shape — see the comment above the check in polish.py.
    assert "detail" not in data


def test_groq_provider_failure_with_a_configured_key_falls_back_to_local_reconstruction(
    monkeypatch,
):
    # A key WAS available (just happened to fail at call time) — this is
    # the genuinely-degraded-but-still-useful case, distinct from having no
    # key at all.
    monkeypatch.setattr(
        polish, "get_settings", lambda: type("S", (), {"groq_api_key": "gsk_configured"})()
    )

    class FailingCompletions:
        async def create(self, **kwargs):
            raise RuntimeError("Groq API is temporarily unavailable")

    class FailingChat:
        completions = FailingCompletions()

    class FailingAsyncGroq:
        def __init__(self, **kwargs):
            self.chat = FailingChat()

    monkeypatch.setattr(polish, "AsyncGroq", FailingAsyncGroq)

    response = client.post("/api/polish/groq", json={"raw_text": "I NOT UNDERSTAND"})

    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "groq"
    assert data["model"] == polish.GROQ_MODEL
    assert data["error"]
    assert data["polished"] == polish.local_asl_reconstruct("I NOT UNDERSTAND")
    assert data["quality_estimate"]["label"] == "low"


def test_groq_success_returns_provider_model_and_quality(monkeypatch):
    class FakeMessage:
        content = "Yesterday I went to the store to buy food."

    class FakeChoice:
        message = FakeMessage()

    class FakeCompletion:
        choices = [FakeChoice()]

    class FakeCompletions:
        async def create(self, **kwargs):
            assert kwargs["model"] == polish.GROQ_MODEL
            assert "Do not add facts" in kwargs["messages"][0]["content"]
            assert "Return ONLY the English sentence" in kwargs["messages"][1]["content"]
            return FakeCompletion()

    class FakeChat:
        completions = FakeCompletions()

    class FakeAsyncGroq:
        def __init__(self, **kwargs):
            self.chat = FakeChat()

    monkeypatch.setattr(polish, "AsyncGroq", FakeAsyncGroq)

    response = client.post(
        "/api/polish/groq",
        json={"raw_text": "YESTERDAY I GO STORE BUY FOOD"},
        headers={"X-Groq-Key": "test-key"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "groq"
    assert data["model"] == polish.GROQ_MODEL
    assert data["polished"] == "Yesterday I went to the store to buy food."
    assert "error" not in data
    assert data["quality_estimate"]["label"] == "high"


# ---------------------------------------------------------------------------
# redact_secret: defense-in-depth against a provider SDK ever echoing the
# API key back inside an exception message that gets returned to the client
# ---------------------------------------------------------------------------


def test_redact_secret_removes_every_occurrence():
    text = "Auth failed for key gsk_abc123 — retry with gsk_abc123 disabled"

    result = polish.redact_secret(text, "gsk_abc123")

    assert "gsk_abc123" not in result
    assert result.count("[redacted]") == 2


def test_redact_secret_ignores_none_and_empty_secrets():
    text = "some error message"

    assert polish.redact_secret(text, None, "") == text


def test_redact_secret_handles_multiple_distinct_secrets():
    text = "key-a and key-b were both rejected"

    result = polish.redact_secret(text, "key-a", "key-b")

    assert "key-a" not in result
    assert "key-b" not in result


def test_groq_default_key_never_appears_in_a_client_facing_error(monkeypatch):
    # The default-tier Groq key is HANDFLOW's own shared secret, not
    # something the (possibly anonymous) caller supplied — if a provider
    # SDK ever embedded it in an exception's string representation, this
    # confirms it's stripped before reaching the response body.
    monkeypatch.setattr(
        polish, "get_settings", lambda: type("S", (), {"groq_api_key": "gsk_super_secret_value"})()
    )

    class FailingCompletions:
        async def create(self, **kwargs):
            raise RuntimeError("Rejected credential: gsk_super_secret_value")

    class FailingChat:
        completions = FailingCompletions()

    class FailingAsyncGroq:
        def __init__(self, **kwargs):
            self.chat = FailingChat()

    monkeypatch.setattr(polish, "AsyncGroq", FailingAsyncGroq)

    response = client.post("/api/polish/groq", json={"raw_text": "I NOT UNDERSTAND"})

    assert response.status_code == 200
    assert "gsk_super_secret_value" not in response.text


# ---------------------------------------------------------------------------
# Gemini: requires a user-supplied key, falls back to local reconstruction
# ---------------------------------------------------------------------------


def test_gemini_requires_key_header():
    response = client.post("/api/polish/gemini", json={"raw_text": "I NOT UNDERSTAND"})

    assert response.status_code == 400


def test_gemini_provider_failure_falls_back_to_local_reconstruction(monkeypatch):
    def raise_configure(**kwargs):
        raise RuntimeError("invalid key")

    monkeypatch.setattr(polish.genai, "configure", raise_configure)

    response = client.post(
        "/api/polish/gemini",
        json={"raw_text": "I NOT UNDERSTAND"},
        headers={"X-Gemini-Key": "bad-key"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "gemini"
    assert data["model"] == polish.GEMINI_MODEL
    assert data["error"]
    assert data["polished"] == polish.local_asl_reconstruct("I NOT UNDERSTAND")


def test_gemini_success_routes_to_documented_model(monkeypatch):
    class FakeResponse:
        text = "What is your name?"

    class FakeModel:
        def __init__(self, name):
            assert name == polish.GEMINI_MODEL

        def generate_content(self, prompt, request_options=None):
            return FakeResponse()

    monkeypatch.setattr(polish.genai, "configure", lambda **kwargs: None)
    monkeypatch.setattr(polish.genai, "GenerativeModel", FakeModel)

    response = client.post(
        "/api/polish/gemini",
        json={"raw_text": "YOU NAME WHAT"},
        headers={"X-Gemini-Key": "test-key"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "gemini"
    assert data["model"] == polish.GEMINI_MODEL
    assert data["polished"] == "What is your name?"


# ---------------------------------------------------------------------------
# Anthropic: requires a user-supplied key, falls back to local reconstruction
# ---------------------------------------------------------------------------


def test_anthropic_requires_key_header():
    response = client.post("/api/polish/anthropic", json={"raw_text": "I NOT UNDERSTAND"})

    assert response.status_code == 400


def test_anthropic_provider_failure_falls_back_to_local_reconstruction(monkeypatch):
    class FakeAsyncAnthropic:
        def __init__(self, **kwargs):
            raise RuntimeError("invalid key")

    monkeypatch.setattr(polish.anthropic, "AsyncAnthropic", FakeAsyncAnthropic)

    response = client.post(
        "/api/polish/anthropic",
        json={"raw_text": "I NOT UNDERSTAND"},
        headers={"X-Anthropic-Key": "bad-key"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "anthropic"
    assert data["model"] == polish.ANTHROPIC_MODEL
    assert data["error"]
    assert data["polished"] == polish.local_asl_reconstruct("I NOT UNDERSTAND")


# ---------------------------------------------------------------------------
# Ollama: local-dev-only backend proxy; frontend normally calls it directly
# ---------------------------------------------------------------------------


def test_ollama_not_running_returns_503(monkeypatch):
    class FakeAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            raise httpx.RequestError("connection refused")

    monkeypatch.setattr(polish.httpx, "AsyncClient", FakeAsyncClient)

    response = client.post(
        "/api/polish/ollama",
        json={"raw_text": "I NOT UNDERSTAND", "model": "llama3.2:3b"},
    )

    assert response.status_code == 503
    assert "Ollama not detected" in response.json()["detail"]


def test_ollama_success_returns_provider_and_model(monkeypatch):
    class FakeResponse:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return {"response": "I don't understand."}

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return FakeResponse()

    monkeypatch.setattr(polish.httpx, "AsyncClient", FakeAsyncClient)

    response = client.post(
        "/api/polish/ollama",
        json={"raw_text": "I NOT UNDERSTAND", "model": "llama3.2:3b"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["provider"] == "ollama"
    assert data["model"] == "llama3.2:3b"
    assert data["polished"] == "I don't understand."
    assert data["quality_estimate"]["label"] == "high"
