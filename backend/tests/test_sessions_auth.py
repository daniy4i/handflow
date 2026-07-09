"""
Endpoint tests for routers/sessions.py against a real (in-memory SQLite)
database, proving the actual IDOR fix — not just that auth is required, but
that one user genuinely cannot read, create-as, or delete another user's
saved sessions. See AUDIT_REPORT.md section 8.1 for the vulnerability this
closes.
"""
from __future__ import annotations

from contextlib import contextmanager

import pytest
from fastapi.testclient import TestClient

from auth import require_authenticated_user
from main import app
from routers.sessions import SESSION_CREATE_RATE_LIMIT

client = TestClient(app)


@contextmanager
def authenticated_as(user_id: str):
    app.dependency_overrides[require_authenticated_user] = lambda: user_id
    try:
        yield
    finally:
        app.dependency_overrides.pop(require_authenticated_user, None)


def test_sessions_endpoints_require_authentication(client_db):
    # No override in place: the real require_authenticated_user dependency
    # runs, and CLERK_JWKS_URL isn't configured in the test environment, so
    # every route should refuse rather than silently accepting the request.
    assert client.get("/api/sessions/me").status_code in (401, 503)
    assert client.post("/api/sessions", json={"raw_sentence": "HELLO"}).status_code in (401, 503)
    assert client.delete("/api/sessions/00000000-0000-0000-0000-000000000000").status_code in (401, 503)


def test_sessions_return_clear_503_when_database_unavailable():
    previous_db_available = getattr(app.state, "db_available", False)
    app.state.db_available = False

    try:
        with authenticated_as("user_a"):
            response = client.get("/api/sessions/me")
    finally:
        app.state.db_available = previous_db_available

    assert response.status_code == 503
    assert "database not connected" in response.json()["detail"]


def test_created_session_is_owned_by_the_verified_caller_not_client_input(client_db):
    with authenticated_as("user_a"):
        # Even though SessionCreate has no user_id field at all, this also
        # proves any attempt to smuggle one in the JSON body is ignored.
        response = client.post(
            "/api/sessions",
            json={
                "raw_sentence": "HELLO WORLD",
                "polished_sentence": "Hello world.",
                "ai_provider_used": "groq",
                "ai_model_used": "llama-3.3-70b",
                "mode_used": "mixed",
                "average_confidence": 0.91,
                "duration_seconds": 12,
                "letter_count": 10,
                "word_count": 2,
                "user_id": "user_b",
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["user_id"] == "user_a"
    assert body["polished_sentence"] == "Hello world."
    assert body["ai_provider_used"] == "groq"
    assert body["ai_model_used"] == "llama-3.3-70b"
    assert body["mode_used"] == "mixed"
    assert body["average_confidence"] == 0.91
    assert body["duration_seconds"] == 12
    assert body["letter_count"] == 10
    assert body["word_count"] == 2


def test_list_only_returns_the_callers_own_sessions(client_db):
    with authenticated_as("user_a"):
        client.post("/api/sessions", json={"raw_sentence": "FIRST"})
        client.post("/api/sessions", json={"raw_sentence": "SECOND"})

    with authenticated_as("user_b"):
        client.post("/api/sessions", json={"raw_sentence": "SOMEONE ELSES SESSION"})
        response = client.get("/api/sessions/me")

    assert response.status_code == 200
    sentences = [session["raw_sentence"] for session in response.json()]
    assert sentences == ["SOMEONE ELSES SESSION"]

    with authenticated_as("user_a"):
        response = client.get("/api/sessions/me")

    assert response.status_code == 200
    sentences = [session["raw_sentence"] for session in response.json()]
    assert sorted(sentences) == ["FIRST", "SECOND"]


def test_cannot_delete_another_users_session(client_db):
    with authenticated_as("user_a"):
        create_response = client.post("/api/sessions", json={"raw_sentence": "PRIVATE"})
        session_id = create_response.json()["id"]

    with authenticated_as("user_b"):
        delete_response = client.delete(f"/api/sessions/{session_id}")

    # Same 404 as "doesn't exist" — an attacker shouldn't be able to tell
    # the difference between "not yours" and "never existed".
    assert delete_response.status_code == 404

    with authenticated_as("user_a"):
        list_response = client.get("/api/sessions/me")

    assert len(list_response.json()) == 1


def test_can_open_own_session_details(client_db):
    with authenticated_as("user_a"):
        create_response = client.post(
            "/api/sessions",
            json={
                "raw_sentence": "YESTERDAY I GO STORE",
                "polished_sentence": "Yesterday I went to the store.",
                "mode_used": "spelling",
                "average_confidence": 0.88,
            },
        )
        session_id = create_response.json()["id"]

        detail_response = client.get(f"/api/sessions/{session_id}")

    assert detail_response.status_code == 200
    body = detail_response.json()
    assert body["raw_sentence"] == "YESTERDAY I GO STORE"
    assert body["polished_sentence"] == "Yesterday I went to the store."
    assert body["mode_used"] == "spelling"
    assert body["average_confidence"] == 0.88


def test_cannot_open_another_users_session_details(client_db):
    with authenticated_as("user_a"):
        create_response = client.post("/api/sessions", json={"raw_sentence": "PRIVATE"})
        session_id = create_response.json()["id"]

    with authenticated_as("user_b"):
        detail_response = client.get(f"/api/sessions/{session_id}")

    assert detail_response.status_code == 404


def test_owner_can_delete_their_own_session(client_db):
    with authenticated_as("user_a"):
        create_response = client.post("/api/sessions", json={"raw_sentence": "DELETE ME"})
        session_id = create_response.json()["id"]

        delete_response = client.delete(f"/api/sessions/{session_id}")
        assert delete_response.status_code == 200
        assert delete_response.json() == {"deleted": True}

        list_response = client.get("/api/sessions/me")
        assert list_response.json() == []


def test_deleting_a_nonexistent_session_returns_404(client_db):
    with authenticated_as("user_a"):
        response = client.delete("/api/sessions/00000000-0000-0000-0000-000000000000")

    assert response.status_code == 404


def test_deleting_an_invalid_session_id_returns_400(client_db):
    with authenticated_as("user_a"):
        response = client.delete("/api/sessions/not-a-uuid")

    assert response.status_code == 400


def test_opening_invalid_session_id_returns_400(client_db):
    with authenticated_as("user_a"):
        response = client.get("/api/sessions/not-a-uuid")

    assert response.status_code == 400


def test_oversized_raw_sentence_is_rejected(client_db):
    from routers.sessions import MAX_TRANSCRIPT_LENGTH

    with authenticated_as("user_a"):
        response = client.post(
            "/api/sessions", json={"raw_sentence": "A" * (MAX_TRANSCRIPT_LENGTH + 1)}
        )

    assert response.status_code == 422


def test_blank_raw_sentence_is_rejected(client_db):
    with authenticated_as("user_a"):
        response = client.post("/api/sessions", json={"raw_sentence": "   "})

    assert response.status_code == 422


def test_invalid_mode_is_rejected(client_db):
    with authenticated_as("user_a"):
        response = client.post(
            "/api/sessions",
            json={"raw_sentence": "HELLO", "mode_used": "admin"},
        )

    assert response.status_code == 422


def test_invalid_average_confidence_is_rejected(client_db):
    with authenticated_as("user_a"):
        response = client.post(
            "/api/sessions",
            json={"raw_sentence": "HELLO", "average_confidence": 1.5},
        )

    assert response.status_code == 422


def test_session_creation_is_rate_limited(client_db):
    # A scripted loop hammering POST /sessions with a valid (or leaked)
    # token should get blocked rather than being able to spam unlimited
    # database writes.
    limit = int(SESSION_CREATE_RATE_LIMIT.split("/")[0])

    with authenticated_as("user_a"):
        for _ in range(limit):
            response = client.post("/api/sessions", json={"raw_sentence": "HELLO"})
            assert response.status_code == 200

        exhausted_response = client.post("/api/sessions", json={"raw_sentence": "HELLO"})

    assert exhausted_response.status_code == 429
