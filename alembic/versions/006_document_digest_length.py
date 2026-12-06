"""Digest length chosen per document (short / concise / detailed).

Revision ID: 006_document_digest_length
Revises: 005_document_review_sync
Create Date: 2026-12-06
"""

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

revision: str = "006_document_digest_length"
down_revision: Union[str, None] = "005_document_review_sync"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    existing = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("documents")}
    if "digest_length" not in existing:
        op.add_column("documents", sa.Column("digest_length", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("documents", "digest_length")
