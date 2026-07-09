from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from fastapi import Request
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from model.asl_grammar import ASLGrammarEngine


PLACEHOLDER_DATABASE_URL = "postgresql+asyncpg://user:pass@localhost:5432/handflow"
DEFAULT_ALLOWED_ORIGINS = "http://localhost:3000"


class Settings(BaseSettings):
    # "development" (default) logs warnings for missing/placeholder config
    # and keeps running; "production" additionally refuses to start on
    # anything that would silently break in front of real users (see
    # validate_settings below). Set ENVIRONMENT=production on Railway.
    environment: str = Field(default="development", alias="ENVIRONMENT")
    database_url: str = Field(
        default=PLACEHOLDER_DATABASE_URL,
        alias="DATABASE_URL",
    )
    groq_api_key: Optional[str] = Field(default=None, alias="GROQ_API_KEY")
    allowed_origins: str = Field(
        default=DEFAULT_ALLOWED_ORIGINS,
        alias="ALLOWED_ORIGINS",
    )
    # JWKS URL for verifying Clerk session tokens server-side, e.g.
    # https://<your-clerk-frontend-api>/.well-known/jwks.json (found in the
    # Clerk dashboard under API Keys -> Show JWT public key). Required for
    # any endpoint that must verify who the caller actually is (see
    # routers/sessions.py) — never trust a client-supplied user id instead.
    clerk_jwks_url: Optional[str] = Field(default=None, alias="CLERK_JWKS_URL")
    # Used only to build the public URL returned by POST
    # /api/sessions/{id}/share, e.g. f"{frontend_url}/t/{share_token}" — set
    # to the real deployed frontend origin (no trailing slash) in
    # production; the localhost default is fine for local dev.
    frontend_url: str = Field(default=DEFAULT_ALLOWED_ORIGINS, alias="FRONTEND_URL")
    asl_vocabulary_path: str = Field(
        default=str(Path(__file__).resolve().parent / "data" / "asl_vocabulary.json"),
        alias="ASL_VOCABULARY_PATH",
    )

    # ── optional DETR gesture engine (backend/recognition/) ─────────────
    # BOTH flags must be true for predict_frame to run, and both default
    # to false. ENABLE_FRAME_INFERENCE is the privacy-critical one: the
    # shipped product's promise is that video frames never leave the
    # user's device, so turning it on requires an explicit opt-in design
    # and a privacy-page update first (validate_settings warns about
    # this). Spelling Mode and the landmark pipeline never consult these.
    enable_detr_gesture_engine: bool = Field(
        default=False, alias="ENABLE_DETR_GESTURE_ENGINE"
    )
    enable_frame_inference: bool = Field(default=False, alias="ENABLE_FRAME_INFERENCE")
    detr_model_bundle_path: str = Field(
        default=str(
            Path(__file__).resolve().parent
            / "ml" / "detr_gesture" / "exports" / "detr_gesture_20260708_225147.pt"
        ),
        alias="DETR_MODEL_BUNDLE_PATH",
    )
    detr_evaluation_report_path: str = Field(
        default=str(
            Path(__file__).resolve().parent
            / "ml" / "detr_gesture" / "runs" / "eval_20260708_230435" / "report.json"
        ),
        alias="DETR_EVALUATION_REPORT_PATH",
    )
    # Optional comma-separated narrowing of the report's classes_safe_to_ship.
    # This can remove classes from production exposure, never add classes
    # that evaluation_report.py did not mark safe.
    detr_shippable_classes: Optional[str] = Field(
        default=None, alias="DETR_SHIPPABLE_CLASSES"
    )
    # None -> use the recommended threshold stored in the evaluation report
    # (falling back to the bundle default only if the report has no value).
    detr_confidence_threshold: Optional[float] = Field(
        default=None, alias="DETR_CONFIDENCE_THRESHOLD"
    )
    detr_max_image_dim: int = Field(default=1920, alias="DETR_MAX_IMAGE_DIM")
    detr_device: str = Field(default="auto", alias="DETR_DEVICE")
    # Process-wide inference budget (per minute) enforced inside the
    # engine itself; any future route should ADD per-client slowapi
    # limits on top (see rate_limit.py).
    detr_rate_limit_per_minute: int = Field(
        default=120, alias="DETR_RATE_LIMIT_PER_MINUTE"
    )

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @property
    def allowed_origins_list(self) -> list[str]:
        return [
            origin.strip()
            for origin in self.allowed_origins.split(",")
            if origin.strip()
        ]

    @property
    def is_production(self) -> bool:
        return self.environment.strip().lower() == "production"

    @property
    def detr_shippable_classes_list(self) -> Optional[list[str]]:
        if self.detr_shippable_classes is None:
            return None
        return [
            item.strip()
            for item in self.detr_shippable_classes.split(",")
            if item.strip()
        ]


class ConfigurationError(RuntimeError):
    """Raised at startup for configuration that must not be allowed to run."""


def validate_settings(settings: Settings) -> list[str]:
    """
    Validates required configuration at startup (see main.py's lifespan).

    Returns a list of human-readable warnings for issues that are allowed
    to run (e.g. optional integrations left unconfigured). Raises
    ConfigurationError for anything that would silently break the app for
    every request — an empty CORS origin list, for example, isn't a
    "degraded mode," it's every browser request failing.

    In production (ENVIRONMENT=production), a few additional checks that
    are only warnings in development become hard failures — better to
    refuse to start than to silently serve a broken deployment.
    """
    warnings: list[str] = []

    if not settings.allowed_origins_list:
        raise ConfigurationError(
            "ALLOWED_ORIGINS resolved to an empty list — no browser origin "
            "would be allowed to call this API. Set at least one origin."
        )

    if "*" in settings.allowed_origins_list:
        message = (
            "ALLOWED_ORIGINS contains a wildcard (\"*\"). Combined with "
            "allow_credentials=True (see main.py's CORS middleware), this "
            "would allow any website to make authenticated requests against "
            "this API on a signed-in user's behalf. List explicit origins "
            "instead, e.g. https://your-frontend.vercel.app."
        )
        if settings.is_production:
            raise ConfigurationError(message)
        warnings.append(message)

    if settings.database_url == PLACEHOLDER_DATABASE_URL:
        message = (
            "DATABASE_URL is not set (using the local placeholder default) — "
            "saved-session endpoints will not work until it's configured."
        )
        if settings.is_production:
            raise ConfigurationError(f"{message} Set DATABASE_URL before deploying to production.")
        warnings.append(message)

    if not settings.groq_api_key:
        warnings.append(
            "GROQ_API_KEY is not set — POST /api/polish/groq will return 503 for "
            "any caller who doesn't supply their own X-Groq-Key header (see "
            "routers/polish.py). Autocomplete and autocorrect are unaffected: "
            "they fall back to local heuristics instead of failing."
        )

    if not settings.clerk_jwks_url:
        warnings.append(
            "CLERK_JWKS_URL is not set — saved-session endpoints will return "
            "503 until it's configured (translation itself is unaffected)."
        )

    if settings.enable_frame_inference:
        warnings.append(
            "ENABLE_FRAME_INFERENCE is ON — the backend will accept raw video "
            "frames for DETR inference if a route exposes it. The shipped "
            "privacy position ('video never leaves your device') no longer "
            "holds unless the frontend privacy page and consent flow have "
            "been updated to describe frame upload as an explicit opt-in."
        )
    if settings.enable_detr_gesture_engine and not Path(settings.detr_model_bundle_path).exists():
        warnings.append(
            "ENABLE_DETR_GESTURE_ENGINE is ON but no model artifact exists at "
            f"DETR_MODEL_BUNDLE_PATH ({settings.detr_model_bundle_path}) — predict_frame will "
            "report 'DETR unavailable' until one is exported via "
            "ml/detr_gesture/export_model.py."
        )
    if settings.enable_detr_gesture_engine and not Path(settings.detr_evaluation_report_path).exists():
        warnings.append(
            "ENABLE_DETR_GESTURE_ENGINE is ON but no evaluation report exists at "
            f"DETR_EVALUATION_REPORT_PATH ({settings.detr_evaluation_report_path}) — "
            "predict_frame will report 'DETR unavailable' until evaluation_report.py "
            "produces a report with classes_safe_to_ship."
        )

    if settings.is_production and settings.allowed_origins_list == [DEFAULT_ALLOWED_ORIGINS]:
        warnings.append(
            "ENVIRONMENT=production but ALLOWED_ORIGINS is still the localhost "
            "default — your deployed frontend's origin will be rejected by CORS "
            "until this is set to its real URL."
        )

    if settings.is_production and settings.frontend_url == DEFAULT_ALLOWED_ORIGINS:
        warnings.append(
            "ENVIRONMENT=production but FRONTEND_URL is still the localhost "
            "default — share links from POST /api/sessions/{id}/share will "
            "point at localhost until this is set to the real deployed URL."
        )

    return warnings


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_asl_grammar_engine() -> ASLGrammarEngine:
    settings = get_settings()
    return ASLGrammarEngine(settings.asl_vocabulary_path)


def get_asl_grammar(request: Request) -> ASLGrammarEngine:
    return getattr(request.app.state, "asl_grammar", get_asl_grammar_engine())
