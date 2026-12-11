#!/usr/bin/env python3
"""Fill the search vector of every text that lives only in MinIO.

A large normalized text / translation is offloaded (``*_key`` set, inline column
NULL), so its generated tsvector column is empty and search never found it.
Alembic 009 added ``normalized_offloaded_tsv`` / ``translated_offloaded_tsv``;
this writes them from the full text, read through ObjectStorage (an archived
document is restored on read). Only those columns are written.

Idempotent: the vector is a pure function of the text, so a re-run writes the
same value. Dry-run by default; ``--apply`` to write.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlalchemy.orm import load_only  # noqa: E402

from data.database import get_db_manager  # noqa: E402
from data.db_models import DigitizedText, Translation  # noqa: E402
from data.search_vectors import sync_offloaded_vector  # noqa: E402
from utils.content_storage import read_text_field  # noqa: E402

_TEXT_COLUMNS = (
    (DigitizedText, DigitizedText.normalized_content, DigitizedText.normalized_content_key),
    (Translation, Translation.translated_content, Translation.translated_content_key),
)


def backfill(db, *, apply: bool) -> dict[str, int]:
    counts = {"offloaded": 0, "written": 0, "missing": 0}
    for model, inline, key in _TEXT_COLUMNS:
        rows = (
            db.query(model)
            .options(load_only(model.id, model.document_id, inline, key))
            .filter(inline.is_(None), key.isnot(None))
            .order_by(model.document_id, model.id)
            .all()
        )
        for row in rows:
            counts["offloaded"] += 1
            object_key = getattr(row, key.key)
            body = read_text_field(inline=None, key=object_key)
            if not body:
                counts["missing"] += 1
                print(
                    f"  ! {model.__tablename__} {row.id} ({row.document_id}): {object_key} missing"
                )
                continue
            print(f"  {model.__tablename__} {row.id} ({row.document_id}): {len(body):,} chars")
            if apply:
                sync_offloaded_vector(db, row, body)
                counts["written"] += 1
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="write (default: dry run)")
    args = parser.parse_args()

    with get_db_manager().session() as db:
        if db.get_bind().dialect.name != "postgresql":
            print("Not PostgreSQL: search uses ILIKE here, nothing to backfill.")
            return 0
        counts = backfill(db, apply=args.apply)
    mode = "applied" if args.apply else "dry run (pass --apply to write)"
    print(f"Done, {mode}: {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
