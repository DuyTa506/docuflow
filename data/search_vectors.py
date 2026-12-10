"""How text becomes search words: one definition shared by the stored tsvector
columns (``data/database.py`` startup ensure, Alembic 008) and the query side
(``services/search_service.py``).

The 'simple' parser has no Chinese word segmentation, so a run of Han characters
is one token. Spacing out every Han character makes each one its own word; the
query side spaces the same way and asks for the characters adjacent.
"""

import re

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
