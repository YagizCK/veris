"""Add device_id and onboarded columns to users for automatic device sessions.

Revision ID: 0003_device_sessions
Revises: 0002_add_user_llm_config
Create Date: 2026-12-20 01:05:00
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0003_device_sessions"
down_revision: Union[str, None] = "0002_add_user_llm_config"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS device_id VARCHAR(64)")
    op.execute(
        "ALTER TABLE users ADD COLUMN IF NOT EXISTS onboarded BOOLEAN NOT NULL DEFAULT TRUE"
    )
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS ix_users_device_id ON users (device_id)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_users_device_id")
    op.execute("ALTER TABLE users DROP COLUMN IF EXISTS onboarded")
    op.execute("ALTER TABLE users DROP COLUMN IF EXISTS device_id")
