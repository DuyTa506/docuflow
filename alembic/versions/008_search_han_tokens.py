"""Index every Han character as its own search word.

The 'simple' parser has no Chinese segmentation: a run of Han characters became
one token, so 建模 never matched 建模与仿真. The generated columns now space out
each Han character (query side: phrases, so the characters stay adjacent).
Postgres cannot ALTER a generated expression, so each column and its GIN index
are dropped and re-added. Same DDL source as ``data/database.py`` startup ensure.

Revision ID: 008_search_han_tokens
Revises: 007_search_tsvector_columns
Create Date: 2026-12-10
"""

from typing import Callable, Sequence, Union

from alembic import op
from data.search_vectors import (
    SEARCH_VECTOR_COLUMNS,
    add_column_ddl,
    drop_column_ddl,
    tsvector_sql,
)

revision: str = "008_search_han_tokens"
down_revision: Union[str, None] = "007_search_tsvector_columns"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def _tsvector_sql_007(source: str) -> str:
    return f"to_tsvector('simple', coalesce({source}, ''))"


def _regenerate(expression: Callable[[str], str]) -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    for table, source, column, index in SEARCH_VECTOR_COLUMNS:
        for ddl in drop_column_ddl(table, column, index):
            op.execute(ddl)
        for ddl in add_column_ddl(table, column, index, expression(source)):
            op.execute(ddl)


def upgrade() -> None:
    _regenerate(tsvector_sql)


def downgrade() -> None:
    _regenerate(_tsvector_sql_007)
