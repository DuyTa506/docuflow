"""One human sign-off per document, and the record of its push to the library.

AI output (OCR, translation, digest) is a draft until a person approves the
document. Only an approved document is pushed to the library; after a push the
document keeps the library's record id so the next push updates that record.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy.orm import Session

from data.db_models import Document

PENDING, APPROVED = "PENDING", "APPROVED"
NOT_SYNCED, SYNCED = "NOT_SYNCED", "SYNCED"


class ReviewRefused(ValueError):
    pass


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat(timespec="seconds") if value else None


def status_view(doc: Document) -> dict:
    return {
        "document_id": doc.id,
        "review_status": doc.review_status or PENDING,
        "reviewed_by": doc.reviewed_by,
        "reviewed_at": _iso(doc.reviewed_at),
        "library_record_id": doc.library_record_id,
        "sync_status": doc.sync_status or NOT_SYNCED,
        "synced_at": _iso(doc.synced_at),
    }


def review_fields(doc: Document) -> dict:
    """The status columns a document listing shows."""
    return {
        "review_status": doc.review_status or PENDING,
        "sync_status": doc.sync_status or NOT_SYNCED,
        "library_record_id": doc.library_record_id,
    }


def is_approved(doc: Document) -> bool:
    return doc.review_status == APPROVED


def set_approved(db: Session, doc: Document, user, *, approved: bool) -> dict:
    if approved:
        if doc.processing_status != "EXTRACTED":
            raise ReviewRefused("Tài liệu chưa OCR xong, chưa duyệt được")
        doc.review_status, doc.reviewed_by, doc.reviewed_at = APPROVED, user.id, datetime.utcnow()
    else:
        doc.review_status, doc.reviewed_by, doc.reviewed_at = PENDING, None, None
    db.commit()
    return status_view(doc)


def mark_synced(db: Session, doc: Document, library_record_id: Optional[str]) -> dict:
    if library_record_id:
        doc.library_record_id = library_record_id
    doc.sync_status, doc.synced_at = SYNCED, datetime.utcnow()
    db.commit()
    return status_view(doc)
