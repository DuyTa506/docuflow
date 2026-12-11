"""How text becomes search words: one definition shared by the chunk writer
(:func:`sync_search_chunks`, Alembic 011) and the query side
(``services/search_service.py``).

The 'simple' parser has no Chinese word segmentation, so a run of Han characters
is one token. Spacing out every Han character makes each one its own word; the
query side spaces the same way and asks for the characters adjacent.

Postgres caps tsvector word positions at 16383: every later word gets 16383, so
a phrase (``<->``) past roughly the first 16k words of a vector never matches,
and each Han character is a word. A text is therefore indexed as bounded,
overlapping chunks (``search_chunks``), each far below the cap.

The whole-text columns of Alembic 007/008/009 (generated ``*_content_tsv``,
app-written ``*_offloaded_tsv``) are dropped by 011; their DDL helpers below stay
for those migrations and 011's downgrade.
"""

import re
from typing import Optional

from sqlalchemy import text

# CJK Extension A, Unified Ideographs, Compatibility Ideographs. Literal
# characters on purpose: Postgres regex does not read Python-style \u escapes.
HAN_CHARS = "[㐀-䶿一-鿿豈-﫿]"

_HAN = re.compile(f"({HAN_CHARS})")

# A run of letters/digits: about one 'simple' word (tags and punctuation give none).
_WORD = re.compile(r"[^\W_]+")

# Words per chunk, and the words of the next chunk each chunk repeats so that a
# phrase of up to CHUNK_OVERLAP_WORDS + 1 words across a split lies whole in one
# chunk. A tsvector also keeps at most 256 positions per word, so a chunk stays
# small enough that only a word making up over a fifth of it loses any. Counted
# words only approximate Postgres positions (a hyphenated word takes three); the
# margin to 16383 covers that.
CHUNK_WORDS = 1000
CHUNK_OVERLAP_WORDS = 100

# (table, source text column, generated tsvector column, GIN index) — 007/008.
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

# (table, inline text column, MinIO key column, app-written tsvector column, GIN index) — 009.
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

# table -> (inline text column, MinIO key column, search_chunks foreign key)
_CHUNK_SOURCES = {
    "digitized_texts": ("normalized_content", "normalized_content_key", "digitized_text_id"),
    "translations": ("translated_content", "translated_content_key", "translation_id"),
}


def space_han(text: str) -> str:
    """Put spaces around every Han character (index and query side alike)."""
    return _HAN.sub(r" \1 ", text)


def query_pieces(query: str) -> list[str]:
    """The whitespace pieces of *query* that have words, Han characters spaced out.

    A piece without words ('---', '+') gives an empty tsquery, which ``&&`` used
    to drop; it is dropped here too."""
    return [space_han(piece) for piece in query.split() if _WORD.search(piece)]


def chunk_text(
    body: str, budget: int = CHUNK_WORDS, overlap: int = CHUNK_OVERLAP_WORDS
) -> list[str]:
    """Split *body* into chunks of about *budget* words, Han characters spaced out.

    Each chunk also repeats the first *overlap* words of the next one. Whitespace
    is collapsed, which changes no word or position: no 'simple' token spans
    whitespace."""
    units = space_han(body).split()
    weights = [len(_WORD.findall(unit)) for unit in units]
    chunks: list[str] = []
    start = 0
    while start < len(units):
        end, size = start, 0
        while end < len(units) and size < budget:
            size += weights[end]
            end += 1
        if size == 0:  # only punctuation left
            break
        tail, extra = end, 0
        while tail < len(units) and extra < overlap:
            extra += weights[tail]
            tail += 1
        chunks.append(" ".join(units[start:tail]))
        start = end
    return chunks


def sync_search_chunks(db, row, full_text: Optional[str] = None) -> None:
    """Rebuild *row*'s ``search_chunks`` from its text (a DigitizedText or Translation).

    Inline text: chunked from the row. Offloaded (inline NULL, key set): chunked
    from *full_text*; ``None`` means this write left the MinIO text alone, so the
    chunks stay. Call after setting the row's text fields; flushes so the row
    exists. Postgres only (elsewhere search uses ILIKE)."""
    if db.get_bind().dialect.name != "postgresql":
        return
    inline, key, foreign_key = _CHUNK_SOURCES[row.__tablename__]
    body = getattr(row, inline)
    if body is None and getattr(row, key):
        if full_text is None:
            return
        body = full_text
    db.flush()
    db.execute(text(f"DELETE FROM search_chunks WHERE {foreign_key} = :id"), {"id": row.id})
    chunks = chunk_text(body or "")
    if not chunks:
        return
    db.execute(
        text(
            f"INSERT INTO search_chunks (document_id, {foreign_key}, chunk_no, tsv) "
            "VALUES (:document_id, :source_id, :chunk_no, "
            "to_tsvector('simple', CAST(:body AS text)))"
        ),
        [
            {"document_id": row.document_id, "source_id": row.id, "chunk_no": n, "body": chunk}
            for n, chunk in enumerate(chunks)
        ],
    )


def tsvector_sql(source: str) -> str:
    """007/008 generated-column expression: every Han character is its own word."""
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
