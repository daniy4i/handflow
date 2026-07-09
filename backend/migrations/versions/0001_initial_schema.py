"""initial schema — translation_sessions

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-07-03

Baseline schema for models/session.py:TranslationSession before later
metadata additions. Written by hand against the model rather than via
`alembic revision --autogenerate` (verified separately against a real
Postgres instance) so this baseline exists even in environments without
a live database connection handy.
"""
from typing import Sequence, Union

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "translation_sessions",
        sa.Column(
            "id",
            sa.Uuid().with_variant(postgresql.UUID(as_uuid=True), "postgresql"),
            primary_key=True,
            nullable=False,
        ),
        sa.Column("user_id", sa.String(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("raw_sentence", sa.Text(), nullable=False),
        sa.Column("polished_sentence", sa.Text(), nullable=True),
        sa.Column("ai_provider_used", sa.String(), nullable=True),
        sa.Column("ai_model_used", sa.String(), nullable=True),
        sa.Column("duration_seconds", sa.Integer(), nullable=False),
        sa.Column("letter_count", sa.Integer(), nullable=False),
        sa.Column("word_count", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_translation_sessions_user_id"),
        "translation_sessions",
        ["user_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_translation_sessions_created_at"),
        "translation_sessions",
        ["created_at"],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index(op.f("ix_translation_sessions_created_at"), table_name="translation_sessions")
    op.drop_index(op.f("ix_translation_sessions_user_id"), table_name="translation_sessions")
    op.drop_table("translation_sessions")
