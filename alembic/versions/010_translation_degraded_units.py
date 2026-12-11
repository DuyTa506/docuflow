"""Translation units that fell back to their source text, per run.

Revision ID: 010_translation_degraded_units
Revises: 009_search_offloaded_text
Create Date: 2026-12-11
"""

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

revision: str = "010_translation_degraded_units"
down_revision: Union[str, None] = "009_search_offloaded_text"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    existing = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("translations")}
    if "degraded_units" not in existing:
        op.add_column("translations", sa.Column("degraded_units", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("translations", "degraded_units")
