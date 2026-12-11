"""
Translation endpoints.

POST /api/v2/documents/{id}/translations                    — Start translation
GET  /api/v2/documents/{id}/translations                    — List translations
GET  /api/v2/documents/{id}/translations/{tid}              — Get specific
GET  /api/v2/documents/{id}/translations/{tid}/download     — Download as .docx file
GET  /api/v2/documents/{id}/translations/{tid}/pages/{n}/view — One page of the PDF (inline)
POST /api/v2/documents/{id}/translations/{tid}/upload       — Override via .txt/.docx file
"""

import asyncio
import logging
from datetime import datetime
from typing import List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Path, Query, Response, UploadFile
from sqlalchemy.orm import Session

from api.dependencies import get_authorized_document, get_current_user, get_db
from api.schemas import (
    TaskSubmittedResponse,
    TranslationListItem,
    TranslationRequest,
    TranslationResponse,
)
from data.db_models import User
from data.repositories import DocumentRepository, TranslationRepository
from services.export_service import PageViewUnavailable, export_service
from services.translation_service import TranslationService
from utils.file_download import build_bytes_file_response, build_stored_file_response
from utils.file_upload import extract_text_from_upload
from utils.preview_cache import preview_cache
from utils.preview_text import PreviewSource, page_range
from utils.translation_elements import deserialize_translated_elements

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2/documents", tags=["translations"])
_svc = TranslationService()
_ELEMENT_MODES = ("element_based", "block_based")


def _preview_source(t) -> PreviewSource:
    """The translation parsed for page windows; read and parsed once per updated_at."""

    def load() -> PreviewSource:
        content = t.translated_content
        if not content:
            return PreviewSource.whole(content)
        if t.translation_mode in _ELEMENT_MODES and (raw := t.translated_elements):
            elements = deserialize_translated_elements(raw)
            return (
                PreviewSource.from_elements(elements) if elements else PreviewSource.whole(content)
            )
        return PreviewSource.from_text(content)

    version = t.updated_at if isinstance(t.updated_at, datetime) else None
    return preview_cache.get_or_load(("translation", t.id), version, load)


@router.post("/{document_id}/translations", response_model=TaskSubmittedResponse)
async def start_translation(
    document_id: str,
    body: TranslationRequest = TranslationRequest(),
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    """Start document translation as a background task."""
    doc = get_authorized_document(document_id, _user, db)
    if doc.processing_status != "EXTRACTED":
        # Manual stage — needs OCR text; same precondition as /analysis.
        raise HTTPException(
            status_code=409,
            detail=(
                f"Tài liệu chưa OCR xong (trạng thái: {doc.processing_status}) — "
                "hãy đợi OCR hoàn thành trước khi dịch."
            ),
        )
    try:
        task_id, translation_id, reused = await _svc.submit_async(
            db, document_id, body.target_language, body.domain, fairness_key=_user.id
        )
    except ValueError as exc:
        msg = str(exc)
        if "not found" in msg.lower():
            raise HTTPException(status_code=404, detail=msg)
        raise HTTPException(status_code=400, detail=msg)
    return TaskSubmittedResponse(
        task_id=task_id,
        resource_id=translation_id,
        message="Tác vụ dịch đang chạy" if reused else "Đã gửi tác vụ dịch",
    )


@router.delete("/{document_id}/translations/{translation_id}")
async def cancel_translation(
    document_id: str,
    translation_id: str,
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    """Cancel a translation: stop Temporal if it is running, and always free
    OPEN Task/Translation rows so admission slots are released."""
    get_authorized_document(document_id, _user, db)
    trans = TranslationRepository(db).get(translation_id, document_id)
    if not trans:
        raise HTTPException(status_code=404, detail="Translation not found")

    from data.db_models import Translation
    from services.pipeline.temporal_client import cancel_translation_workflow
    from services.task_manager import TaskManager

    cancelled_wf = await cancel_translation_workflow(document_id, trans.target_language)

    trans_row = db.query(Translation).filter(Translation.id == translation_id).first()
    open_trans = trans_row is not None and trans_row.status in ("PENDING", "IN_PROGRESS")
    task = TaskManager.fail_latest_open(
        db,
        document_id,
        "TRANSLATE",
        translation_id=translation_id,
        target_language=trans.target_language,
        commit=False,
    )
    if not cancelled_wf and not open_trans and task is None:
        raise HTTPException(status_code=409, detail="Không có tác vụ dịch đang chạy để hủy")
    if open_trans:
        trans_row.status = "FAILED"
    db.commit()
    from config.capacity import SLOT_TRANSLATE
    from services.pipeline.job_queue import kick_queue

    kick_queue(SLOT_TRANSLATE)
    return {"cancelled": True, "translation_id": translation_id}


@router.get("/{document_id}/translations", response_model=List[TranslationListItem])
def list_translations(
    document_id: str,
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    """List all translations for a document."""
    get_authorized_document(document_id, _user, db)
    trans_repo = TranslationRepository(db)
    translations = trans_repo.list(document_id)
    return [
        TranslationListItem(
            id=t.id,
            document_id=t.document_id,
            target_language=t.target_language,
            translation_mode=t.translation_mode,
            status=t.status,
            created_at=t.created_at.isoformat() if t.created_at else None,
            updated_at=t.updated_at.isoformat() if t.updated_at else None,
        )
        for t in translations
    ]


@router.get("/{document_id}/translations/{translation_id}", response_model=TranslationResponse)
def get_translation(
    document_id: str,
    translation_id: str,
    preview_pages: Optional[int] = Query(
        None,
        ge=1,
        description="If set, return only a preview of the first N pages.",
    ),
    page_from: int = Query(
        1,
        ge=1,
        description="With preview_pages, return pages page_from … page_from+N-1.",
    ),
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    """Get a specific translation."""
    get_authorized_document(document_id, _user, db)
    trans_repo = TranslationRepository(db)
    doc_repo = DocumentRepository(db)
    if preview_pages:
        # A page window reads the row's blobs only on a preview-cache miss.
        t = trans_repo.get(translation_id, document_id, load_blobs=False)
    else:
        t = trans_repo.get(translation_id, document_id)
    if not t:
        raise HTTPException(status_code=404, detail="Translation not found")

    truncated = False
    if preview_pages:
        # A page window must not load every Page row just to count them.
        total_page_count = doc_repo.count_pages(document_id) or None
        source = _preview_source(t)
        if source.max_page is not None:
            total_page_count = source.max_page
        content, truncated = source.window(preview_pages, page_from)
    else:
        content = t.translated_content
        total_pages = doc_repo.get_pages(document_id)
        total_page_count = len(total_pages) if total_pages else None

    first_page, last_page = page_range(page_from, preview_pages, total_page_count)
    if preview_pages and content and last_page is None and total_page_count:
        content, truncated = "", True

    return TranslationResponse(
        id=t.id,
        document_id=t.document_id,
        target_language=t.target_language,
        translated_content=content,
        translation_mode=t.translation_mode,
        status=t.status,
        truncated=truncated,
        total_pages=total_page_count,
        page_from=first_page,
        page_to=last_page,
        degraded_units=_degraded_count(t),
        created_at=t.created_at.isoformat() if t.created_at else None,
        updated_at=t.updated_at.isoformat() if t.updated_at else None,
    )


def _degraded_count(t) -> Optional[int]:
    """Count from ``Translation.degraded_units`` ({"count", "samples"}), if recorded."""
    report = getattr(t, "degraded_units", None)
    count = report.get("count") if isinstance(report, dict) else None
    return count if isinstance(count, int) else None


@router.get("/{document_id}/translations/{translation_id}/download")
async def download_translation(
    document_id: str,
    translation_id: str,
    source: str = Query(
        "auto",
        pattern="^(auto|structured|flat)$",
        description="auto=docx file or spatial elements when available; structured=spatial; flat=legacy markdown",
    ),
    format: str = Query(
        "docx",
        pattern="^(docx|pdf)$",
        description="docx=Word; pdf=layout PDF (hybrid renderer) or overlay rollback",
    ),
    pdf_mode: str = Query(
        "auto",
        pattern="^(auto|layout|reflow)$",
        description="PDF only: auto=layout with reflow fallback; layout=fixed page; reflow=readable",
    ),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Download a translation as .docx or .pdf (streamed from MinIO cache)."""

    def _load():
        # The row carries the MB-sized translation: read it off the event loop.
        doc = get_authorized_document(document_id, user, db)
        return doc, TranslationRepository(db).get(translation_id, document_id)

    doc, t = await asyncio.to_thread(_load)
    if not t:
        raise HTTPException(status_code=404, detail="Translation not found")
    if t.status != "COMPLETED":
        raise HTTPException(status_code=409, detail="Translation is not yet complete")

    try:
        key, filename, media_type, data = await asyncio.to_thread(
            export_service.get_or_build_translation_export,
            db,
            doc,
            t,
            source=source,
            fmt=format,
            pdf_mode=pdf_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Translation export failed for %s (%s)", translation_id, format)
        raise HTTPException(status_code=500, detail=f"Export failed: {exc}") from exc

    if data is not None:
        export_service.schedule_export_put(key, data, content_type=media_type)
        return build_bytes_file_response(data, filename, media_type)

    return await asyncio.to_thread(
        build_stored_file_response, key, download_name=filename, content_type=media_type
    )


@router.get("/{document_id}/translations/{translation_id}/pages/{page_number}/view")
def view_translation_page(
    document_id: str,
    translation_id: str,
    page_number: int = Path(..., ge=1),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Page ``page_number`` of the translation PDF download as a 1-page inline PDF.

    404: no such translation / page, or not finished. 409: no page layout (DOCX, flat text).
    """
    doc = get_authorized_document(document_id, user, db)
    t = TranslationRepository(db).get(translation_id, document_id)
    if not t:
        raise HTTPException(status_code=404, detail="Translation not found")
    try:
        data = export_service.translation_page_pdf(db, doc, t, page_number)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PageViewUnavailable as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return Response(
        content=data,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="translation_page_{page_number:04d}.pdf"'
        },
    )


@router.post(
    "/{document_id}/translations/{translation_id}/upload", response_model=TranslationResponse
)
async def upload_translation(
    document_id: str,
    translation_id: str,
    file: UploadFile = File(..., description="Corrected translation as .txt or .docx"),
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    """Override translation content by uploading a corrected .txt or .docx file."""
    get_authorized_document(document_id, _user, db)
    text = await extract_text_from_upload(file)
    trans_repo = TranslationRepository(db)
    t = trans_repo.update(translation_id, document_id, text)
    if not t:
        raise HTTPException(status_code=404, detail="Translation not found")
    from utils.storage_keys import translation_file_key

    for ext in ("docx", "pdf"):
        export_service.storage.delete(translation_file_key(document_id, translation_id, ext))
    return TranslationResponse(
        id=t.id,
        document_id=t.document_id,
        target_language=t.target_language,
        translated_content=t.translated_content,
        translation_mode=t.translation_mode,
        status=t.status,
        degraded_units=_degraded_count(t),
        created_at=t.created_at.isoformat() if t.created_at else None,
        updated_at=t.updated_at.isoformat() if t.updated_at else None,
    )
