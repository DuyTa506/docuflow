#!/usr/bin/env python3
"""Flag existing pages with their OCR quality (pages.ocr_quality), without re-OCR.

Alembic 012 added the column; extraction sets it for new pages. For a page still
NULL: a failed page → degenerate; a page with text → text_layer (Docling or DOCX)
or ok (OCR; a past retry is not recorded, so never ``recovered``); a page without
text → blank or empty_text from its stored page image, read through
ObjectStorage only for those pages (an archived document is restored on that
read). A page whose image cannot be read stays NULL.

Idempotent: only NULL pages are touched, so extraction-time flags are kept.
Dry-run by default; ``--apply`` to write. Prints the pages worth re-OCRing
(empty_text: ink but no text) per document.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sqlalchemy.orm import load_only  # noqa: E402

from data.database import get_db_manager  # noqa: E402
from data.db_models import Document, Page  # noqa: E402
from services.extractors.ocr_extractor import (  # noqa: E402
    OCR_QUALITY_EMPTY_TEXT,
    classify_page_quality,
)

_NATIVE_TEXT_FORMATS = {"docx", "doc"}


def _page_image(page: Page, storage):
    if page.image_key:
        try:
            return storage.get_bytes(page.image_key)
        except Exception as exc:
            print(
                f"  ! {page.document_id} p.{page.page_number}: {page.image_key} unreadable: {exc}"
            )
            return None
    return page.image_base64  # legacy inline image, or None


def backfill(db, *, storage, apply: bool) -> dict:
    native = {
        doc_id
        for (doc_id,) in db.query(Document.id).filter(Document.format.in_(_NATIVE_TEXT_FORMATS))
    }
    pages = (
        db.query(Page)
        .options(
            load_only(
                Page.id,
                Page.document_id,
                Page.page_number,
                Page.page_type,
                Page.markdown_content,
                Page.image_key,
            )
        )
        .filter(Page.ocr_quality.is_(None))
        .order_by(Page.document_id, Page.page_number)
        .all()
    )
    counts: Counter = Counter()
    empty_text: dict[str, list[int]] = {}
    written = 0
    for page in pages:
        page_type = "text" if page.document_id in native else page.page_type
        has_text = bool((page.markdown_content or "").strip())
        image = None if has_text else _page_image(page, storage)
        flag = classify_page_quality(page.markdown_content, page_type=page_type, image=image)
        counts[flag or "unknown"] += 1
        if flag == OCR_QUALITY_EMPTY_TEXT:
            empty_text.setdefault(page.document_id, []).append(page.page_number)
        if apply and flag is not None:
            page.ocr_quality = flag
            written += 1
    if apply:
        db.flush()
    return {"counts": dict(counts), "empty_text_pages": empty_text, "written": written}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--apply", action="store_true", help="write (default: dry run)")
    args = parser.parse_args()

    from services.object_storage import get_object_storage

    with get_db_manager().session() as db:
        report = backfill(db, storage=get_object_storage(), apply=args.apply)
    mode = "applied" if args.apply else "dry run (pass --apply to write)"
    print(f"Done, {mode}: {report['written']} page(s) written")
    for flag, n in sorted(report["counts"].items()):
        print(f"  {flag:12s} {n}")
    print("Pages with ink but no text (worth re-OCRing):")
    for doc_id, pages in sorted(report["empty_text_pages"].items()):
        print(f"  {doc_id}: {pages}")
    if not report["empty_text_pages"]:
        print("  none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
