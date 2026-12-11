"""Per-page OCR quality flag: tells a blank page from one whose text OCR dropped.

``pages.ocr_quality`` is one of ok | blank | empty_text | recovered | degenerate |
text_layer, set at extraction time; NULL means unknown. Fill existing pages with
``scripts/backfill_page_quality.py --apply``.

Revision ID: 012_page_ocr_quality
Revises: 011_search_chunks
Create Date: 2026-12-11
"""

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

revision: str = "012_page_ocr_quality"
down_revision: Union[str, None] = "011_search_chunks"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    existing = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("pages")}
    if "ocr_quality" not in existing:
        op.add_column("pages", sa.Column("ocr_quality", sa.String(), nullable=True))


def downgrade() -> None:
    op.drop_column("pages", "ocr_quality")
