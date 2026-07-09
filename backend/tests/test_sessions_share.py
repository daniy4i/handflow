"""
Endpoint tests for the shareable-transcript feature in routers/sessions.py:
POST/DELETE /api/sessions/{id}/share (owner-only) and the public,
no-auth GET /api/share/{token}. The public endpoint must never leak
user_id or any other identifying field — that's the whole point of a
"read-only, no sign-in" share link.
"""
from __future__ import annotations

from contextlib import contextmanager

from fastapi.testclient import TestClient

from auth import require_authenticated_user
from main import app

client = TestClient(app)


@contextmanager
def authenticated_as(user_id: str):
    app.dependency_overrides[require_authenticated_user] = lambda: user_id
    try:
        yield
    finally:
        app.dependency_overrides.pop(require_authenticated_user, None)


def _create_session(**overrides):
    payload = {
        "raw_sentence": "YESTERDAY I GO STORE",
        "polished_sentence": "Yesterday I went to the store.",
        "ai_provider_used": "groq",
        "word_count": 4,
    }
    payload.update(overrides)
    return client.post("/api/sessions", json=payload)


def test_owner_can_create_a_share_link(client_db):
    with authenticated_as("user_a"):
        session_id = _create_session().json()["id"]
        response = client.post(f"/api/sessions/{session_id}/share")

    assert response.status_code == 200
    share_url = response.json()["share_url"]
    assert "/t/" in share_url
    token = share_url.rsplit("/t/", 1)[1]
    assert len(token) >= 6


def test_non_owner_cannot_create_a_share_link(client_db):
    with authenticated_as("user_a"):
        session_id = _create_session().json()["id"]

    with authenticated_as("user_b"):
        response = client.post(f"/api/sessions/{session_id}/share")

    assert response.status_code == 404


def test_share_endpoint_requires_authentication(client_db):
    with authenticated_as("user_a"):
        session_id = _create_session().json()["id"]

    response = client.post(f"/api/sessions/{session_id}/share")

    assert response.status_code in (401, 503)


def test_shared_transcript_is_publicly_readable_without_auth(client_db):
    with authenticated_as("user_a"):
        session_id = _create_session().json()["id"]
        share_url = client.post(f"/api/sessions/{session_id}/share").json()["share_url"]

    token = share_url.rsplit("/t/", 1)[1]

    # No authenticated_as() here at all -- this is the point.
    response = client.get(f"/api/share/{token}")

    assert response.status_code == 200
    body = response.json()
    assert body["raw_sentence"] == "YESTERDAY I GO STORE"
    assert body["polished_sentence"] == "Yesterday I went to the store."
    assert body["ai_provider_used"] == "groq"
    assert body["word_count"] == 4
    assert "created_at" in body


def test_shared_transcript_never_leaks_user_id_or_pii(client_db):
    with authenticated_as("user_a"):
        session_id = _create_session().json()["id"]
        share_url = client.post(f"/api/sessions/{session_id}/share").json()["share_url"]

    token = share_url.rsplit("/t/", 1)[1]
    response = client.get(f"/api/share/{token}")

    body = response.json()
    assert "user_id" not in body
    assert "id" not in body
    assert "share_token" not in body


def test_unknown_share_token_returns_404(client_db):
    response = client.get("/api/share/doesnotexist")

    assert response.status_code == 404


def test_owner_can_remove_a_share_link(client_db):
    with authenticated_as("user_a"):
        session_id = _create_session().json()["id"]
        share_url = client.post(f"/api/sessions/{session_id}/share").json()["share_url"]
        token = share_url.rsplit("/t/", 1)[1]

        remove_response = client.delete(f"/api/sessions/{session_id}/share")

    assert remove_response.status_code == 200
    assert remove_response.json() == {"unshared": True}

    dead_link_response = client.get(f"/api/share/{token}")
    assert dead_link_response.status_code == 404


def test_non_owner_cannot_remove_someone_elses_share_link(client_db):
    with authenticated_as("user_a"):
        session_id = _create_session().json()["id"]
        share_url = client.post(f"/api/sessions/{session_id}/share").json()["share_url"]
        token = share_url.rsplit("/t/", 1)[1]

    with authenticated_as("user_b"):
        response = client.delete(f"/api/sessions/{session_id}/share")

    assert response.status_code == 404
    # The original owner's link must still work -- a stranger's failed
    # attempt shouldn't have any side effect on it.
    assert client.get(f"/api/share/{token}").status_code == 200


def test_resharing_rotates_the_token_and_kills_the_old_link(client_db):
    with authenticated_as("user_a"):
        session_id = _create_session().json()["id"]
        first_url = client.post(f"/api/sessions/{session_id}/share").json()["share_url"]
        second_url = client.post(f"/api/sessions/{session_id}/share").json()["share_url"]

    first_token = first_url.rsplit("/t/", 1)[1]
    second_token = second_url.rsplit("/t/", 1)[1]

    assert first_token != second_token
    assert client.get(f"/api/share/{first_token}").status_code == 404
    assert client.get(f"/api/share/{second_token}").status_code == 200
