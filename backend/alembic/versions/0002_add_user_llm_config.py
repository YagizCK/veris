"""Add llm_config JSONB column to users table.

Revision ID: 0002_add_user_llm_config
Revises: 0001_initial_schema
Create Date: 2026-12-20 00:00:00
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_add_user_llm_config"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS llm_config JSONB")


def downgrade() -> None:
    op.drop_column("users", "llm_config")
