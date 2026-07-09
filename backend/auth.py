from __future__ import annotations

from functools import lru_cache
from typing import Optional

import jwt
from fastapi import Header, HTTPException

from config import get_settings


@lru_cache
def _get_jwks_client() -> jwt.PyJWKClient:
    settings = get_settings()
    if not settings.clerk_jwks_url:
        raise RuntimeError("CLERK_JWKS_URL is not configured")
    # PyJWKClient caches fetched signing keys internally, so this client can
    # safely be reused (and is, via lru_cache) across requests.
    return jwt.PyJWKClient(settings.clerk_jwks_url)


def _issuer_from_jwks_url(jwks_url: str) -> str:
    return jwks_url.rsplit("/.well-known/jwks.json", 1)[0]


async def require_authenticated_user(
    authorization: Optional[str] = Header(default=None),
) -> str:
    """
    Verifies a Clerk session JWT and returns the verified user id (the
    token's `sub` claim).

    Endpoints that read/write per-user data (e.g. saved sessions) must use
    this dependency and use ONLY the id it returns as the identity for that
    request. Never trust a client-supplied user_id from a request body or
    URL path instead — that was a full IDOR vulnerability (see
    AUDIT_REPORT.md section 8.1) and is exactly what this dependency exists
    to close off.
    """
    settings = get_settings()
    if not settings.clerk_jwks_url:
        raise HTTPException(
            status_code=503,
            detail="Authentication is not configured on this server",
        )

    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing bearer token")

    token = authorization.removeprefix("Bearer ").strip()
    if not token:
        raise HTTPException(status_code=401, detail="Missing bearer token")

    try:
        jwks_client = _get_jwks_client()
        signing_key = jwks_client.get_signing_key_from_jwt(token)
        payload = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            issuer=_issuer_from_jwks_url(settings.clerk_jwks_url),
            options={"require": ["exp", "sub", "iat"]},
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail=f"Invalid or expired token: {exc}") from exc

    user_id = payload.get("sub")
    if not user_id or not isinstance(user_id, str):
        raise HTTPException(status_code=401, detail="Token missing subject claim")

    return user_id
