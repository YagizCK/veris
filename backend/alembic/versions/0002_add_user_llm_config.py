"""Add llm_config JSONB column to users table.

Revision ID: 0002_add_user_llm_config
Revises: 0001_initial_schema
Create Date: 2026-12-20 00:00:00
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0002_add_user_llm_config"
down_revision: str | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS llm_config JSONB")


def downgrade() -> None:
    op.drop_column("users", "llm_config")
