#!/usr/bin/env python3
"""Rebuild the search chunks of every content and translation text.

Alembic 011 replaced the whole-text tsvector columns, whose word positions stop
at 16383, with ``search_chunks``: bounded, overlapping chunks of each text
(``data/search_vectors.py``). This fills it for every normalized text and
translation, inline or offloaded to MinIO (read through ObjectStorage, so an
archived document is restored on read). Only ``search_chunks`` is written.

Idempotent: a text's chunks are replaced by a pure function of the text, so a
re-run writes the same rows. Dry-run by default; ``--apply`` to write.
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
from data.search_vectors import chunk_text, sync_search_chunks  # noqa: E402
from utils.content_storage import read_text_field  # noqa: E402

_TEXT_COLUMNS = (
    (DigitizedText, DigitizedText.normalized_content, DigitizedText.normalized_content_key),
    (Translation, Translation.translated_content, Translation.translated_content_key),
)


def backfill(db, *, apply: bool) -> dict[str, int]:
    counts = {"texts": 0, "chunks": 0, "written": 0, "missing": 0}
    for model, inline, key in _TEXT_COLUMNS:
        rows = (
            db.query(model)
            .options(load_only(model.id, model.document_id, inline, key))
            .order_by(model.document_id, model.id)
            .all()
        )
        for row in rows:
            counts["texts"] += 1
            object_key = getattr(row, key.key)
            body = read_text_field(inline=getattr(row, inline.key), key=object_key)
            if not body:
                if object_key:
                    counts["missing"] += 1
                    print(
                        f"  ! {model.__tablename__} {row.id} ({row.document_id}): "
                        f"{object_key} missing"
                    )
                continue
            chunks = len(chunk_text(body))
            counts["chunks"] += chunks
            print(
                f"  {model.__tablename__} {row.id} ({row.document_id}): "
                f"{len(body):,} chars, {chunks} chunks"
            )
            if apply:
                sync_search_chunks(db, row, body)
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
