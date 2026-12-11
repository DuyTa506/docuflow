"""
Document approval and library sync.

GET  /api/v2/documents/{id}/review        → review + sync status
PUT  /api/v2/documents/{id}/review        → {"approved": true|false}
POST /api/v2/documents/{id}/library-sync  → push an approved document's results to the library
"""

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, StrictBool
from sqlalchemy.orm import Session

from api.dependencies import get_authorized_document, get_current_user, get_db, require_role
from config.settings import settings
from data.db_models import IntegrationJob, User
from services import document_review_service as review
from services.document_access import REVIEWER
from services.export_service import export_service
from services.integration_delivery import deliver_mssql
from workflows.activities.integration_activities import _sink

router = APIRouter(prefix="/api/v2/documents", tags=["review"])

# Approval and the library push belong to the reviewer ("Hiệu đính, phê duyệt") only:
# not to whoever uploaded the document, and not to ADMIN, who manages accounts.
_approver = require_role(REVIEWER)


class ReviewRequest(BaseModel):
    approved: StrictBool


@router.get("/{document_id}/review")
def get_review(
    document_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Whether a person has approved the document, and whether it reached the library."""
    return review.status_view(get_authorized_document(document_id, user, db))


@router.put("/{document_id}/review")
def set_review(
    document_id: str,
    body: ReviewRequest,
    db: Session = Depends(get_db),
    user: User = Depends(_approver),
):
    """Approve (or withdraw approval of) the whole document. OCR must be finished."""
    doc = get_authorized_document(document_id, user, db)
    try:
        view = review.set_approved(db, doc, user, approved=body.approved)
    except review.ReviewRefused as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    # The digest's admin block is derived from the approval; a cached export predates it.
    export_service.invalidate_digest_export(document_id)
    return view


@router.post("/{document_id}/library-sync")
def sync_to_library(
    document_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(_approver),
):
    """Write the approved document's results into the library database.

    The document must have come from the library (an integration job); a repeat
    sync updates the same library record.
    """
    doc = get_authorized_document(document_id, user, db)
    if not review.is_approved(doc):
        raise HTTPException(status_code=409, detail="Tài liệu chưa được duyệt")
    job = (
        db.query(IntegrationJob)
        .filter(IntegrationJob.document_id == document_id)
        .order_by(IntegrationJob.created_at.desc())
        .first()
    )
    if job is None:
        raise HTTPException(status_code=409, detail="Tài liệu không đến từ hệ thống thư viện")
    sink = _sink(settings.integration_mssql_url, settings.integration_mssql_schema)
    if sink is None:
        raise HTTPException(status_code=503, detail="Chưa cấu hình kết nối CSDL thư viện")
    try:
        deliver_mssql(db, job, settings.integration_public_base_url, final=True, sink=sink)
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Ghi sang thư viện thất bại: {type(exc).__name__}"
        )
    db.refresh(doc)
    return review.status_view(doc)
