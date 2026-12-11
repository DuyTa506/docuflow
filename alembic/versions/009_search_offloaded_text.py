"""Search vectors for text offloaded to MinIO.

Large texts live in MinIO (``*_key``) with a NULL inline column, so the generated
tsvector columns of 007/008 are empty for them and those documents could not be
found by content. A plain tsvector column per table holds the same expression
over the full text, written by the app (``data/search_vectors.sync_offloaded_vector``)
and by ``scripts/backfill_search_vectors.py``. Same DDL as ``data/database.py``
startup ensure.

Revision ID: 009_search_offloaded_text
Revises: 008_search_han_tokens
Create Date: 2026-12-11
"""

from typing import Sequence, Union

from alembic import op
from data.search_vectors import (
    OFFLOADED_VECTOR_COLUMNS,
    add_plain_column_ddl,
    drop_column_ddl,
)

revision: str = "009_search_offloaded_text"
down_revision: Union[str, None] = "008_search_han_tokens"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    for table, _inline, _key, column, index in OFFLOADED_VECTOR_COLUMNS:
        for ddl in add_plain_column_ddl(table, column, index):
            op.execute(ddl)


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    for table, _inline, _key, column, index in OFFLOADED_VECTOR_COLUMNS:
        for ddl in drop_column_ddl(table, column, index):
            op.execute(ddl)
