"""Document approval and library sync status.

Revision ID: 005_document_review_sync
Revises: 004_integration_tables
Create Date: 2026-12-02
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "005_document_review_sync"
down_revision: Union[str, None] = "004_integration_tables"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_COLUMNS = [
    sa.Column("review_status", sa.String(), nullable=False, server_default="PENDING"),
    sa.Column("reviewed_by", sa.String(), nullable=True),
    sa.Column("reviewed_at", sa.DateTime(), nullable=True),
    sa.Column("library_record_id", sa.String(), nullable=True),
    sa.Column("sync_status", sa.String(), nullable=False, server_default="NOT_SYNCED"),
    sa.Column("synced_at", sa.DateTime(), nullable=True),
]


def upgrade() -> None:
    existing = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("documents")}
    for col in _COLUMNS:
        if col.name not in existing:
            op.add_column("documents", col)
    indexes = {i["name"] for i in sa.inspect(op.get_bind()).get_indexes("documents")}
    if "ix_documents_library_record_id" not in indexes:
        op.create_index("ix_documents_library_record_id", "documents", ["library_record_id"])


def downgrade() -> None:
    op.drop_index("ix_documents_library_record_id", table_name="documents")
    for col in reversed(_COLUMNS):
        op.drop_column("documents", col.name)
