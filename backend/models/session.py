from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, Float, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column

from database import Base


class TranslationSession(Base):
    __tablename__ = "translation_sessions"

    id: Mapped[uuid.UUID] = mapped_column(
        # Generic Uuid (not the postgres-dialect-specific UUID type) compiles
        # to a native UUID column on Postgres but also works on SQLite,
        # which is what backend/tests use for a real, dependency-free DB
        # fixture instead of mocking the ORM layer.
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    user_id: Mapped[str] = mapped_column(String, index=True, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
        nullable=False,
    )
    raw_sentence: Mapped[str] = mapped_column(Text, nullable=False)
    polished_sentence: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    ai_provider_used: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    ai_model_used: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    mode_used: Mapped[Optional[str]] = mapped_column(String, nullable=True)
    duration_seconds: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    letter_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    word_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    average_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    # NULL means "not shared" (the default/common case). Set by
    # POST /api/sessions/{id}/share, cleared by DELETE of the same, looked
    # up (with no auth) by GET /api/share/{token}. Unique so a token can
    # never resolve to more than one session.
    share_token: Mapped[Optional[str]] = mapped_column(String, unique=True, index=True, nullable=True)
