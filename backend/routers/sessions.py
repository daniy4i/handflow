# Deliberately NOT using `from __future__ import annotations` here — see the
# identical comment in routers/polish.py. slowapi's @limiter.limit(...)
# decorator on create_session below breaks FastAPI's body-parameter
# resolution if this file uses postponed (string) annotations. No PEP 604
# `X | Y` union syntax is used below, so this is safe on Python 3.9+.
import secrets
import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from auth import require_authenticated_user
from config import get_settings
from database import get_db
from models.session import TranslationSession
from rate_limit import limiter


router = APIRouter(tags=["sessions"])

# A real user might save several sessions in a sitting; this is generous
# enough for that while still blocking a scripted loop from spamming
# database writes with a valid (or leaked) token.
SESSION_CREATE_RATE_LIMIT = "20/minute"


def require_db(request: Request) -> None:
    """
    The database is optional at the app level (translation works without
    it) but required for these endpoints specifically. Fail with a clear
    503 here rather than letting a DB-touching query below raise an opaque
    connection error mid-request — see main.py's lifespan, which sets
    app.state.db_available once at startup after a real connectivity check.
    """
    if not getattr(request.app.state, "db_available", False):
        raise HTTPException(
            status_code=503,
            detail="Sessions are temporarily unavailable (database not connected).",
        )


# A saved transcript is a session's worth of signed sentences — generous
# headroom against a client sending an oversized payload to bloat storage,
# not a tight fit for real usage.
MAX_TRANSCRIPT_LENGTH = 5000
MAX_LABEL_LENGTH = 100
MAX_SESSION_SECONDS = 24 * 60 * 60  # a saved session shouldn't claim to be longer than a day
VALID_SESSION_MODES = {"spelling", "gesture", "mixed", "demo"}


class SessionCreate(BaseModel):
    # No user_id field: identity comes only from the verified bearer token
    # (see auth.require_authenticated_user), never from client input.
    raw_sentence: str = Field(min_length=1, max_length=MAX_TRANSCRIPT_LENGTH)
    polished_sentence: Optional[str] = Field(default=None, max_length=MAX_TRANSCRIPT_LENGTH)
    ai_provider_used: Optional[str] = Field(default=None, max_length=MAX_LABEL_LENGTH)
    ai_model_used: Optional[str] = Field(default=None, max_length=MAX_LABEL_LENGTH)
    mode_used: Optional[str] = Field(default=None, max_length=MAX_LABEL_LENGTH)
    duration_seconds: int = Field(default=0, ge=0, le=MAX_SESSION_SECONDS)
    letter_count: int = Field(default=0, ge=0)
    word_count: int = Field(default=0, ge=0)
    average_confidence: Optional[float] = Field(default=None, ge=0, le=1)

    @field_validator("raw_sentence")
    @classmethod
    def raw_sentence_must_not_be_blank(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Session transcript cannot be empty")
        return stripped

    @field_validator("polished_sentence", "ai_provider_used", "ai_model_used", "mode_used")
    @classmethod
    def strip_optional_text(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None

        stripped = value.strip()
        return stripped or None

    @field_validator("mode_used")
    @classmethod
    def mode_must_be_known(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None

        normalized = value.lower()
        if normalized not in VALID_SESSION_MODES:
            raise ValueError(
                "mode_used must be one of: "
                + ", ".join(sorted(VALID_SESSION_MODES))
            )
        return normalized


class SessionResponse(BaseModel):
    id: str
    user_id: str
    created_at: datetime
    raw_sentence: str
    polished_sentence: Optional[str]
    ai_provider_used: Optional[str]
    ai_model_used: Optional[str]
    mode_used: Optional[str]
    duration_seconds: int
    letter_count: int
    word_count: int
    average_confidence: Optional[float]
    # Present (non-null) only if this session currently has an active share
    # link. Safe to expose to the owner (unlike routers/share, which is
    # deliberately public) -- lets the frontend show [Remove link] instead
    # of [Share] without an extra round trip, and rebuild the share URL
    # client-side from its own origin.
    share_token: Optional[str]


def serialize_session(session: TranslationSession) -> SessionResponse:
    return SessionResponse(
        id=str(session.id),
        user_id=session.user_id,
        created_at=session.created_at,
        raw_sentence=session.raw_sentence,
        polished_sentence=session.polished_sentence,
        ai_provider_used=session.ai_provider_used,
        ai_model_used=session.ai_model_used,
        mode_used=session.mode_used,
        duration_seconds=session.duration_seconds,
        letter_count=session.letter_count,
        word_count=session.word_count,
        average_confidence=session.average_confidence,
        share_token=session.share_token,
    )


async def get_owned_session(
    session_id: str,
    user_id: str,
    db: AsyncSession,
) -> TranslationSession:
    try:
        parsed_session_id = uuid.UUID(session_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid session id")

    try:
        session = await db.get(TranslationSession, parsed_session_id)
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503,
            detail="Sessions are temporarily unavailable. Please try again.",
        ) from exc

    # Same 404 whether the session doesn't exist or belongs to someone else
    # — don't let this endpoint be used to enumerate valid session ids.
    if session is None or session.user_id != user_id:
        raise HTTPException(status_code=404, detail="Session not found")

    return session


@router.post("/sessions", response_model=SessionResponse, dependencies=[Depends(require_db)])
@limiter.limit(SESSION_CREATE_RATE_LIMIT)
async def create_session(
    request: Request,
    payload: SessionCreate,
    user_id: str = Depends(require_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> SessionResponse:
    try:
        session = TranslationSession(user_id=user_id, **payload.model_dump())
        db.add(session)
        await db.commit()
        await db.refresh(session)
        return serialize_session(session)
    except SQLAlchemyError as exc:
        await db.rollback()
        raise HTTPException(
            status_code=503,
            detail="Could not save session because the database is unavailable. Please try again.",
        ) from exc


@router.get("/sessions/me", response_model=list[SessionResponse], dependencies=[Depends(require_db)])
async def list_my_sessions(
    user_id: str = Depends(require_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> list[SessionResponse]:
    try:
        result = await db.execute(
            select(TranslationSession)
            .where(TranslationSession.user_id == user_id)
            .order_by(TranslationSession.created_at.desc())
            .limit(20)
        )
        return [serialize_session(session) for session in result.scalars()]
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503,
            detail="Could not load sessions because the database is unavailable. Please try again.",
        ) from exc


@router.get("/sessions/{session_id}", response_model=SessionResponse, dependencies=[Depends(require_db)])
async def get_session_details(
    session_id: str,
    user_id: str = Depends(require_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> SessionResponse:
    session = await get_owned_session(session_id, user_id, db)
    return serialize_session(session)


@router.delete("/sessions/{session_id}", dependencies=[Depends(require_db)])
async def delete_session(
    session_id: str,
    user_id: str = Depends(require_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, bool]:
    session = await get_owned_session(session_id, user_id, db)

    try:
        await db.delete(session)
        await db.commit()
    except SQLAlchemyError as exc:
        await db.rollback()
        raise HTTPException(
            status_code=503,
            detail="Could not delete session because the database is unavailable. Please try again.",
        ) from exc

    return {"deleted": True}


class ShareUrlResponse(BaseModel):
    share_url: str


class SharedTranscriptResponse(BaseModel):
    raw_sentence: str
    polished_sentence: Optional[str]
    created_at: datetime
    word_count: int
    ai_provider_used: Optional[str]


@router.post(
    "/sessions/{session_id}/share",
    response_model=ShareUrlResponse,
    dependencies=[Depends(require_db)],
)
async def share_session(
    session_id: str,
    user_id: str = Depends(require_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> ShareUrlResponse:
    session = await get_owned_session(session_id, user_id, db)

    # 6 random bytes -> 8 url-safe base64 characters. Re-sharing an
    # already-shared session rotates the token (the old link stops working)
    # rather than returning the existing one, matching how the frontend's
    # [Remove link] -> [Share] round trip is expected to behave.
    token = secrets.token_urlsafe(6)

    try:
        session.share_token = token
        await db.commit()
    except SQLAlchemyError as exc:
        await db.rollback()
        raise HTTPException(
            status_code=503,
            detail="Could not create a share link because the database is unavailable. Please try again.",
        ) from exc

    settings = get_settings()
    frontend_url = settings.frontend_url.rstrip("/")
    return ShareUrlResponse(share_url=f"{frontend_url}/t/{token}")


@router.delete("/sessions/{session_id}/share", dependencies=[Depends(require_db)])
async def unshare_session(
    session_id: str,
    user_id: str = Depends(require_authenticated_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, bool]:
    session = await get_owned_session(session_id, user_id, db)

    try:
        session.share_token = None
        await db.commit()
    except SQLAlchemyError as exc:
        await db.rollback()
        raise HTTPException(
            status_code=503,
            detail="Could not remove the share link because the database is unavailable. Please try again.",
        ) from exc

    return {"unshared": True}


@router.get(
    "/share/{share_token}",
    response_model=SharedTranscriptResponse,
    dependencies=[Depends(require_db)],
)
async def get_shared_transcript(
    share_token: str,
    db: AsyncSession = Depends(get_db),
) -> SharedTranscriptResponse:
    """
    Deliberately public — no auth dependency. This is the whole point of a
    share link: anyone who has it can view the transcript, no sign-in
    required. Returns only the fields a stranger should ever see; never
    user_id or any other identifying field from the row.
    """
    try:
        result = await db.execute(
            select(TranslationSession).where(TranslationSession.share_token == share_token)
        )
        session = result.scalar_one_or_none()
    except SQLAlchemyError as exc:
        raise HTTPException(
            status_code=503,
            detail="Could not load this transcript because the database is unavailable. Please try again.",
        ) from exc

    if session is None:
        raise HTTPException(status_code=404, detail="Shared transcript not found")

    return SharedTranscriptResponse(
        raw_sentence=session.raw_sentence,
        polished_sentence=session.polished_sentence,
        created_at=session.created_at,
        word_count=session.word_count,
        ai_provider_used=session.ai_provider_used,
    )
