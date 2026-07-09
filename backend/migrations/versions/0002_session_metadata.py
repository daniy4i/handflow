"""add session metadata fields

Revision ID: 0002_session_metadata
Revises: 0001_initial_schema
Create Date: 2026-07-03

Adds fields needed by the product history/details UI:
mode_used and average_confidence. Both are nullable so existing saved
sessions remain valid.
"""
from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002_session_metadata"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("translation_sessions", sa.Column("mode_used", sa.String(), nullable=True))
    op.add_column(
        "translation_sessions",
        sa.Column("average_confidence", sa.Float(), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("translation_sessions", "average_confidence")
    op.drop_column("translation_sessions", "mode_used")
