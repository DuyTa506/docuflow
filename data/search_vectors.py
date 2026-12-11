"""How text becomes search words: one definition shared by the stored tsvector
columns (``data/database.py`` startup ensure, Alembic 008) and the query side
(``services/search_service.py``).

The 'simple' parser has no Chinese word segmentation, so a run of Han characters
is one token. Spacing out every Han character makes each one its own word; the
query side spaces the same way and asks for the characters adjacent.

A text offloaded to MinIO has a NULL inline column, so its generated column is
empty. The app writes the same expression over the full text into a plain
``*_offloaded_tsv`` column (Alembic 009, :func:`sync_offloaded_vector`).
"""

import re
from typing import Optional

from sqlalchemy import text

# CJK Extension A, Unified Ideographs, Compatibility Ideographs. Literal
# characters on purpose: Postgres regex does not read Python-style \u escapes.
HAN_CHARS = "[㐀-䶿一-鿿豈-﫿]"

_HAN = re.compile(f"({HAN_CHARS})")

# (table, source text column, generated tsvector column, GIN index)
SEARCH_VECTOR_COLUMNS: tuple[tuple[str, str, str, str], ...] = (
    (
        "digitized_texts",
        "normalized_content",
        "normalized_content_tsv",
        "ix_digitized_texts_normalized_tsv",
    ),
    (
        "translations",
        "translated_content",
        "translated_content_tsv",
        "ix_translations_translated_tsv",
    ),
)

# (table, inline text column, MinIO key column, app-written tsvector column, GIN index)
OFFLOADED_VECTOR_COLUMNS: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "digitized_texts",
        "normalized_content",
        "normalized_content_key",
        "normalized_offloaded_tsv",
        "ix_digitized_texts_normalized_offloaded_tsv",
    ),
    (
        "translations",
        "translated_content",
        "translated_content_key",
        "translated_offloaded_tsv",
        "ix_translations_translated_offloaded_tsv",
    ),
)

_OFFLOADED_BY_TABLE = {entry[0]: entry for entry in OFFLOADED_VECTOR_COLUMNS}


def space_han(text: str) -> str:
    """Query-side twin of the regexp_replace in :func:`tsvector_sql`."""
    return _HAN.sub(r" \1 ", text)


def tsvector_sql(source: str) -> str:
    """Generated-column expression: every Han character is its own 'simple' word."""
    return (
        f"to_tsvector('simple', regexp_replace(coalesce({source}, ''), "
        f"'({HAN_CHARS})', ' \\1 ', 'g'))"
    )


def add_column_ddl(table: str, column: str, index: str, expression: str) -> tuple[str, str]:
    return (
        f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} tsvector "
        f"GENERATED ALWAYS AS ({expression}) STORED",
        f"CREATE INDEX IF NOT EXISTS {index} ON {table} USING GIN ({column})",
    )


def drop_column_ddl(table: str, column: str, index: str) -> tuple[str, str]:
    return (
        f"DROP INDEX IF EXISTS {index}",
        f"ALTER TABLE {table} DROP COLUMN IF EXISTS {column}",
    )


def add_plain_column_ddl(table: str, column: str, index: str) -> tuple[str, str]:
    return (
        f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} tsvector",
        f"CREATE INDEX IF NOT EXISTS {index} ON {table} USING GIN ({column})",
    )


def sync_offloaded_vector(db, row, full_text: Optional[str] = None) -> None:
    """Keep *row*'s ``*_offloaded_tsv`` equal to the words of its MinIO text.

    Offloaded (inline NULL, key set): the generated-column expression over
    *full_text*; ``None`` means this write left the MinIO text alone, so the
    vector stays. Inline text: NULL (the generated column covers it). Call after
    setting the row's text fields; flushes so the row exists. Postgres only."""
    if db.get_bind().dialect.name != "postgresql":
        return
    table, inline, key, column, _index = _OFFLOADED_BY_TABLE[row.__tablename__]
    offloaded = getattr(row, inline) is None and bool(getattr(row, key))
    if offloaded and full_text is None:
        return
    db.flush()
    if offloaded:
        value, params = tsvector_sql("CAST(:body AS text)"), {"body": full_text, "id": row.id}
    else:
        value, params = "NULL", {"id": row.id}
    db.execute(text(f"UPDATE {table} SET {column} = {value} WHERE id = :id"), params)
