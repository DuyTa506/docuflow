"""Word search over bounded text chunks instead of one vector per whole text.

Postgres caps tsvector positions at 16383: every later word gets 16383, so a
phrase past roughly the first 16k words of a book never matched, and a Chinese
query (each Han character is a word) failed early. ``search_chunks`` holds the
words of each text in overlapping chunks far below the cap
(``data/search_vectors.py``); the whole-text columns of 007/008/009 have no
other reader and are dropped. Fill the table with
``scripts/backfill_search_vectors.py --apply``.

Downgrade re-adds the whole-text columns; the generated ones refill themselves,
the offloaded ones stay empty until the 009-era backfill runs.

Revision ID: 011_search_chunks
Revises: 010_translation_degraded_units
Create Date: 2026-12-11
"""

from typing import Sequence, Union

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op
from data.search_vectors import (
    OFFLOADED_VECTOR_COLUMNS,
    SEARCH_VECTOR_COLUMNS,
    add_column_ddl,
    add_plain_column_ddl,
    drop_column_ddl,
    tsvector_sql,
)

revision: str = "011_search_chunks"
down_revision: Union[str, None] = "010_translation_degraded_units"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_TABLE = "search_chunks"


def upgrade() -> None:
    bind = op.get_bind()
    # The API's create_all makes the table when it starts before this runs.
    if not sa.inspect(bind).has_table(_TABLE):
        op.create_table(
            _TABLE,
            sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
            sa.Column(
                "document_id",
                sa.String(),
                sa.ForeignKey("documents.id", ondelete="CASCADE"),
                nullable=False,
            ),
            sa.Column(
                "digitized_text_id",
                sa.String(),
                sa.ForeignKey("digitized_texts.id", ondelete="CASCADE"),
                nullable=True,
            ),
            sa.Column(
                "translation_id",
                sa.String(),
                sa.ForeignKey("translations.id", ondelete="CASCADE"),
                nullable=True,
            ),
            sa.Column("chunk_no", sa.Integer(), nullable=False),
            sa.Column(
                "tsv", sa.Text().with_variant(postgresql.TSVECTOR(), "postgresql"), nullable=False
            ),
            sa.CheckConstraint(
                "(digitized_text_id IS NULL) <> (translation_id IS NULL)",
                name="ck_search_chunks_one_source",
            ),
        )
        for column in ("document_id", "digitized_text_id", "translation_id"):
            op.create_index(f"ix_{_TABLE}_{column}", _TABLE, [column])
        op.create_index(
            "ix_search_chunks_tsv",
            _TABLE,
            ["tsv"],
            postgresql_using="gin",
            postgresql_with={"fastupdate": "off"},
        )

    if bind.dialect.name != "postgresql":
        return
    for table, _source, column, index in SEARCH_VECTOR_COLUMNS:
        for ddl in drop_column_ddl(table, column, index):
            op.execute(ddl)
    for table, _inline, _key, column, index in OFFLOADED_VECTOR_COLUMNS:
        for ddl in drop_column_ddl(table, column, index):
            op.execute(ddl)


def downgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        for table, source, column, index in SEARCH_VECTOR_COLUMNS:
            for ddl in add_column_ddl(table, column, index, tsvector_sql(source)):
                op.execute(ddl)
        for table, _inline, _key, column, index in OFFLOADED_VECTOR_COLUMNS:
            for ddl in add_plain_column_ddl(table, column, index):
                op.execute(ddl)
    op.drop_table(_TABLE)
