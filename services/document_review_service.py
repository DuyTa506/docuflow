"""One human sign-off per document, and the record of its push to the library.

AI output (OCR, translation, digest) is a draft until a person approves the
document. Only an approved document is pushed to the library; after a push the
document keeps the library's record id so the next push updates that record.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy.orm import Session

from data.db_models import Document, IntegrationClient, User
from utils.time_utils import utcnow

PENDING, APPROVED = "PENDING", "APPROVED"
NOT_SYNCED, SYNCED = "NOT_SYNCED", "SYNCED"
# `reviewed_at` is stored in UTC; the digest's "Ngày nhập CSDL" is a Vietnamese date (no DST).
_VN_OFFSET = timedelta(hours=7)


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
        doc.review_status, doc.reviewed_by, doc.reviewed_at = APPROVED, user.id, utcnow()
    else:
        doc.review_status, doc.reviewed_by, doc.reviewed_at = PENDING, None, None
    db.commit()
    return status_view(doc)


def _display_name(user: Optional[User]) -> str:
    if user is None:
        return ""
    return (user.full_name or "").strip() or user.username


def approval_admin_values(db: Session, doc: Document) -> dict:
    """What an approval says in the digest's "Thông tin quản trị CSDL" block.

    Empty while the document is a draft. Once approved: the summariser
    (`reviewer`) is the document's owner — left empty for a document that came
    in through the library integration, whose owner is a service account — the
    reviewer (`reviewer_approved`) is whoever approved it, and the entry date is
    the approval date. Derived at assembly, never stored, so an unapprove clears it.
    """
    if getattr(doc, "review_status", None) != APPROVED:
        return {}
    owner = db.get(User, doc.user_id) if doc.user_id else None
    from_integration = (
        owner is not None
        and db.query(IntegrationClient.id)
        .filter(IntegrationClient.service_user_id == owner.id)
        .first()
        is not None
    )
    approver = db.get(User, doc.reviewed_by) if doc.reviewed_by else None
    approved_at = doc.reviewed_at + _VN_OFFSET if doc.reviewed_at else None
    return {
        "reviewer": "" if from_integration else _display_name(owner),
        "reviewer_approved": _display_name(approver),
        "entry_date": approved_at.strftime("%d/%m/%Y") if approved_at else "",
    }


def mark_synced(db: Session, doc: Document, library_record_id: Optional[str]) -> dict:
    if library_record_id:
        doc.library_record_id = library_record_id
    doc.sync_status, doc.synced_at = SYNCED, utcnow()
    db.commit()
    return status_view(doc)
