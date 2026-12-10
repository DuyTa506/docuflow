"""Stored tsvector columns + GIN indexes for content and translation word search.

The expression index on digitized_texts was ignored on small tables, so every
search re-parsed the full text; translations were scanned with ILIKE. A stored
generated column keeps the parsed words on the row, cheap with or without the
index. Same DDL as ``data/database.py::_SEARCH_VECTOR_DDL`` (startup ensure).

Revision ID: 007_search_tsvector_columns
Revises: 006_document_digest_length
Create Date: 2026-12-10
"""

from typing import Sequence, Union

from alembic import op

revision: str = "007_search_tsvector_columns"
down_revision: Union[str, None] = "006_document_digest_length"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_UPGRADE = (
    "ALTER TABLE digitized_texts ADD COLUMN IF NOT EXISTS normalized_content_tsv tsvector "
    "GENERATED ALWAYS AS (to_tsvector('simple', coalesce(normalized_content, ''))) STORED",
    "CREATE INDEX IF NOT EXISTS ix_digitized_texts_normalized_tsv "
    "ON digitized_texts USING GIN (normalized_content_tsv)",
    "ALTER TABLE translations ADD COLUMN IF NOT EXISTS translated_content_tsv tsvector "
    "GENERATED ALWAYS AS (to_tsvector('simple', coalesce(translated_content, ''))) STORED",
    "CREATE INDEX IF NOT EXISTS ix_translations_translated_tsv "
    "ON translations USING GIN (translated_content_tsv)",
    "DROP INDEX IF EXISTS ix_digitized_texts_fts",
)

_DOWNGRADE = (
    "DROP INDEX IF EXISTS ix_translations_translated_tsv",
    "ALTER TABLE translations DROP COLUMN IF EXISTS translated_content_tsv",
    "DROP INDEX IF EXISTS ix_digitized_texts_normalized_tsv",
    "ALTER TABLE digitized_texts DROP COLUMN IF EXISTS normalized_content_tsv",
    "CREATE INDEX IF NOT EXISTS ix_digitized_texts_fts ON digitized_texts USING GIN "
    "(to_tsvector('simple', coalesce(normalized_content, '')))",
)


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    for ddl in _UPGRADE:
        op.execute(ddl)


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    for ddl in _DOWNGRADE:
        op.execute(ddl)
