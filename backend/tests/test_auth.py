"""
Unit tests for auth.require_authenticated_user — the dependency that fixes
the session IDOR (AUDIT_REPORT.md section 8.1). These test the token
verification logic in isolation, without needing a real Clerk instance:
PyJWKClient and jwt.decode are monkeypatched, but the header-parsing,
error-mapping, and "never trust anything but the verified sub claim" logic
in auth.py itself runs for real.
"""
from __future__ import annotations

import pytest
import jwt as pyjwt
from fastapi import HTTPException

import auth


class _FakeSigningKey:
    key = "fake-public-key"


class _FakeJwksClient:
    def get_signing_key_from_jwt(self, token: str) -> _FakeSigningKey:
        return _FakeSigningKey()


def _configure_clerk(monkeypatch: pytest.MonkeyPatch, jwks_url: str | None) -> None:
    settings = type("S", (), {"clerk_jwks_url": jwks_url})()
    monkeypatch.setattr(auth, "get_settings", lambda: settings)


async def test_returns_503_when_clerk_is_not_configured(monkeypatch: pytest.MonkeyPatch):
    _configure_clerk(monkeypatch, None)

    with pytest.raises(HTTPException) as excinfo:
        await auth.require_authenticated_user(authorization="Bearer whatever")

    assert excinfo.value.status_code == 503


async def test_rejects_missing_authorization_header(monkeypatch: pytest.MonkeyPatch):
    _configure_clerk(monkeypatch, "https://example.clerk.accounts.dev/.well-known/jwks.json")

    with pytest.raises(HTTPException) as excinfo:
        await auth.require_authenticated_user(authorization=None)

    assert excinfo.value.status_code == 401


async def test_rejects_non_bearer_authorization_header(monkeypatch: pytest.MonkeyPatch):
    _configure_clerk(monkeypatch, "https://example.clerk.accounts.dev/.well-known/jwks.json")

    with pytest.raises(HTTPException) as excinfo:
        await auth.require_authenticated_user(authorization="Basic dXNlcjpwYXNz")

    assert excinfo.value.status_code == 401


async def test_rejects_empty_bearer_token(monkeypatch: pytest.MonkeyPatch):
    _configure_clerk(monkeypatch, "https://example.clerk.accounts.dev/.well-known/jwks.json")

    with pytest.raises(HTTPException) as excinfo:
        await auth.require_authenticated_user(authorization="Bearer ")

    assert excinfo.value.status_code == 401


async def test_rejects_a_token_that_fails_verification(monkeypatch: pytest.MonkeyPatch):
    _configure_clerk(monkeypatch, "https://example.clerk.accounts.dev/.well-known/jwks.json")
    monkeypatch.setattr(auth, "_get_jwks_client", lambda: _FakeJwksClient())

    def raise_expired(*args, **kwargs):
        raise pyjwt.ExpiredSignatureError("token expired")

    monkeypatch.setattr(auth.jwt, "decode", raise_expired)

    with pytest.raises(HTTPException) as excinfo:
        await auth.require_authenticated_user(authorization="Bearer some.jwt.token")

    assert excinfo.value.status_code == 401


async def test_rejects_a_token_with_no_subject_claim(monkeypatch: pytest.MonkeyPatch):
    _configure_clerk(monkeypatch, "https://example.clerk.accounts.dev/.well-known/jwks.json")
    monkeypatch.setattr(auth, "_get_jwks_client", lambda: _FakeJwksClient())
    monkeypatch.setattr(auth.jwt, "decode", lambda *a, **k: {"iat": 1, "exp": 2})

    with pytest.raises(HTTPException) as excinfo:
        await auth.require_authenticated_user(authorization="Bearer some.jwt.token")

    assert excinfo.value.status_code == 401


async def test_returns_the_verified_subject_claim(monkeypatch: pytest.MonkeyPatch):
    _configure_clerk(monkeypatch, "https://example.clerk.accounts.dev/.well-known/jwks.json")
    monkeypatch.setattr(auth, "_get_jwks_client", lambda: _FakeJwksClient())
    monkeypatch.setattr(
        auth.jwt,
        "decode",
        lambda *a, **k: {"sub": "user_real_verified_id", "iat": 1, "exp": 2},
    )

    user_id = await auth.require_authenticated_user(authorization="Bearer some.jwt.token")

    assert user_id == "user_real_verified_id"


def test_issuer_is_derived_from_jwks_url():
    jwks_url = "https://example.clerk.accounts.dev/.well-known/jwks.json"
    assert auth._issuer_from_jwks_url(jwks_url) == "https://example.clerk.accounts.dev"
