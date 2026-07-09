"""
Tests for config.validate_settings — the startup env-var validation that
makes main.py's lifespan fail fast on genuinely broken configuration
(empty CORS origins, a placeholder DATABASE_URL in production) while only
warning about optional-but-missing integrations (GROQ_API_KEY,
CLERK_JWKS_URL) so the app still starts in a degraded-but-functional mode.
"""
from __future__ import annotations

import pytest

from config import ConfigurationError, PLACEHOLDER_DATABASE_URL, Settings, validate_settings


def _settings(
    *,
    environment: str = "development",
    database_url: str = "postgresql+asyncpg://real:creds@db.example.com:5432/handflow",
    groq_api_key: object = "gsk_real_key",
    allowed_origins: str = "https://app.example.com",
    clerk_jwks_url: object = "https://example.clerk.accounts.dev/.well-known/jwks.json",
) -> Settings:
    # Settings' fields use `alias=...` without `populate_by_name=True`, so
    # pydantic-settings only accepts the ALIAS (env var) names here — passing
    # the Python attribute names (e.g. `database_url=`) is silently ignored
    # in favor of whatever's actually in the environment/.env file.
    return Settings(
        ENVIRONMENT=environment,
        DATABASE_URL=database_url,
        GROQ_API_KEY=groq_api_key,
        ALLOWED_ORIGINS=allowed_origins,
        CLERK_JWKS_URL=clerk_jwks_url,
    )


def test_fully_configured_settings_produce_no_warnings():
    warnings = validate_settings(_settings())

    assert warnings == []


def test_empty_allowed_origins_is_always_a_hard_error():
    settings = _settings(allowed_origins="   ,  ,")

    with pytest.raises(ConfigurationError, match="ALLOWED_ORIGINS"):
        validate_settings(settings)


def test_placeholder_database_url_warns_in_development():
    settings = _settings(environment="development", database_url=PLACEHOLDER_DATABASE_URL)

    warnings = validate_settings(settings)

    assert any("DATABASE_URL" in warning for warning in warnings)


def test_placeholder_database_url_is_a_hard_error_in_production():
    settings = _settings(environment="production", database_url=PLACEHOLDER_DATABASE_URL)

    with pytest.raises(ConfigurationError, match="DATABASE_URL"):
        validate_settings(settings)


def test_missing_groq_key_warns_but_does_not_raise():
    settings = _settings(groq_api_key=None)

    warnings = validate_settings(settings)

    assert any("GROQ_API_KEY" in warning for warning in warnings)


def test_missing_clerk_jwks_url_warns_but_does_not_raise():
    settings = _settings(clerk_jwks_url=None)

    warnings = validate_settings(settings)

    assert any("CLERK_JWKS_URL" in warning for warning in warnings)


def test_wildcard_allowed_origins_is_a_hard_error_in_production():
    settings = _settings(environment="production", allowed_origins="*")

    with pytest.raises(ConfigurationError, match="wildcard"):
        validate_settings(settings)


def test_wildcard_allowed_origins_warns_in_development():
    settings = _settings(environment="development", allowed_origins="*")

    warnings = validate_settings(settings)

    assert any("wildcard" in warning for warning in warnings)


def test_wildcard_mixed_with_real_origins_is_still_flagged():
    settings = _settings(environment="production", allowed_origins="https://app.example.com,*")

    with pytest.raises(ConfigurationError, match="wildcard"):
        validate_settings(settings)


def test_default_origins_in_production_warns():
    settings = _settings(environment="production", allowed_origins="http://localhost:3000")

    warnings = validate_settings(settings)

    assert any("ALLOWED_ORIGINS" in warning and "production" in warning for warning in warnings)


def test_default_origins_in_development_does_not_warn_about_production():
    settings = _settings(environment="development", allowed_origins="http://localhost:3000")

    warnings = validate_settings(settings)

    assert not any("production" in warning for warning in warnings)


def test_is_production_property():
    assert _settings(environment="production").is_production is True
    assert _settings(environment="Production").is_production is True  # case-insensitive
    assert _settings(environment="development").is_production is False
