"""add share_token to translation_sessions

Revision ID: 0003_share_token
Revises: 0002_session_metadata
Create Date: 2026-07-03

Adds the column backing shareable transcript links
(POST/DELETE /api/sessions/{id}/share, GET /api/share/{token}). NULL means
"not shared" -- the common case. Unique so a token can never resolve to
more than one session.
"""
from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0003_share_token"
down_revision: Union[str, None] = "0002_session_metadata"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "translation_sessions",
        sa.Column("share_token", sa.String(), nullable=True),
    )
    op.create_index(
        "ix_translation_sessions_share_token",
        "translation_sessions",
        ["share_token"],
        unique=True,
    )


def downgrade() -> None:
    op.drop_index("ix_translation_sessions_share_token", table_name="translation_sessions")
    op.drop_column("translation_sessions", "share_token")
