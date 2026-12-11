"""
Document management endpoints (v2).

POST   /api/v2/documents/upload
POST   /api/v2/documents/{id}/extract
POST   /api/v2/documents/{id}/text/upload   — Override OCR/extracted text via file
GET    /api/v2/documents
GET    /api/v2/documents/{id}
GET    /api/v2/documents/{id}/text
GET    /api/v2/documents/{id}/text/download — Download OCR/normalized text as .txt file
GET    /api/v2/documents/{id}/text/pages/{n}/view — One page of the OCR PDF (inline)
GET    /api/v2/documents/{id}/pages
GET    /api/v2/documents/{id}/elements
DELETE /api/v2/documents/{id}
"""

import asyncio
import logging
import os
from typing import List, Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Path,
    Query,
    Request,
    Response,
    UploadFile,
)
from sqlalchemy.orm import Session

from api.dependencies import get_authorized_document, get_current_user, get_db
from api.schemas import (
    DocumentDetailResponse,
    DocumentListItem,
    DocumentListResponse,
    DocumentTextResponse,
    DocumentUploadResponse,
    ElementListItem,
    PageListItem,
    ReviewStatus,
    SyncStatus,
    TaskSubmittedResponse,
)
from config.settings import settings
from data.db_models import Task, User
from data.repositories import DocumentRepository
from data.repositories.document_repo import delete_document_cascade
from services.document_access import REVIEWER, visible_documents
from services.document_review_service import review_fields
from services.document_service import DocumentService
from services.export_service import PageViewUnavailable, export_service
from services.pipeline.temporal_client import (
    cancel_extraction_workflow,
    terminate_document_workflows,
)
from utils.digest_format import document_display_title, normalize_digest_length
from utils.file_download import build_bytes_file_response, build_stored_file_response
from utils.file_upload import extract_text_from_upload
from utils.upload_convert import UPLOAD_EXTENSIONS, convert_upload

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v2/documents", tags=["documents"])
_doc_svc = DocumentService()


# ── Upload ──────────────────────────────────────────────────────────


@router.post("/upload", response_model=DocumentUploadResponse, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    title: Optional[str] = Form(None),
    source_language: str = Form("en"),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Upload a PDF / image / DOCX / DOC file and register it as a document."""
    # Ensure upload directory exists
    os.makedirs(settings.upload_dir, exist_ok=True)

    if settings.max_documents_per_user > 0 and user.role != "ADMIN":
        owned = DocumentRepository(db).count_for_user(user.id)
        if owned >= settings.max_documents_per_user:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Document quota reached ({owned}/{settings.max_documents_per_user}). "
                    "Delete unused documents or ask an admin."
                ),
            )

    # Save file to a temp path; service moves it under uploads/<doc_id>/
    import uuid

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {sorted(UPLOAD_EXTENSIONS)}",
        )

    content_length = file.headers.get("content-length") if file.headers else None
    if content_length:
        try:
            if int(content_length) > settings.max_upload_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds the {settings.max_upload_bytes} byte upload limit.",
                )
        except ValueError:
            pass

    tmp_name = f"_upload_{uuid.uuid4().hex}{ext}"
    dest = os.path.join(settings.upload_dir, tmp_name)
    upload_file = file.file
    max_bytes = settings.max_upload_bytes
    original_filename = file.filename

    stored = dest  # what to clean up: conversion replaces the temp file

    def _copy_and_upload():
        nonlocal stored
        copied = 0
        with open(dest, "wb") as out:
            while True:
                chunk = upload_file.read(1024 * 1024)
                if not chunk:
                    break
                copied += len(chunk)
                if copied > max_bytes:
                    raise ValueError(f"File exceeds the {max_bytes} byte upload limit.")
                out.write(chunk)
        # DjVu/TIFF/ODT/EPUB… become a format extraction reads; the row keeps
        # the name the user uploaded.
        stored = convert_upload(dest)
        return _doc_svc.upload_document(
            db,
            file_path_on_disk=stored,
            original_filename=original_filename,
            user_id=user.id,
            title=title,
            source_language=source_language,
        )

    def _discard_temp():
        for path in {dest, stored}:
            try:
                os.remove(path)
            except OSError:
                pass

    try:
        doc = await asyncio.to_thread(_copy_and_upload)
    except ValueError as exc:
        _discard_temp()
        msg = str(exc)
        if "upload limit" in msg:
            raise HTTPException(status_code=413, detail=msg) from exc
        # Unreadable/password-protected PDF — reject up front with the
        # actionable message instead of letting OCR fail opaquely later.
        raise HTTPException(status_code=400, detail=msg) from exc
    except RuntimeError as exc:
        # Conversion failed (missing tool, broken source) — the message says
        # what to install or to upload instead.
        _discard_temp()
        logger.warning("Upload conversion failed for %s: %s", original_filename, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception:
        _discard_temp()
        raise

    # Auto-trigger OCR/extraction — the user shouldn't need a second click.
    # A submit failure (e.g. Temporal briefly down) must not fail the upload:
    # the document is saved and extraction can be started manually.
    extract_task_id = None
    if settings.auto_extract_on_upload:
        try:
            extract_task_id, _ = await _doc_svc.submit_extraction_async(
                db, doc.id, fairness_key=user.id
            )
        except Exception as exc:
            import logging

            logging.getLogger(__name__).warning(
                "Auto-extraction submit failed for %s (upload still OK): %s", doc.id, exc
            )

    return DocumentUploadResponse(
        document_id=doc.id,
        title=doc.title,
        format=doc.format,
        total_pages=doc.total_pages,
        processing_status=doc.processing_status,
        extract_task_id=extract_task_id,
    )


# ── Trigger unified extraction ──────────────────────────────────────


@router.post("/{document_id}/extract", response_model=TaskSubmittedResponse)
async def start_extraction(
    document_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """
    Start unified extraction as a background task.

    Routes automatically based on document format:
    - DOCX / DOC  → python-docx (DOC first converted via LibreOffice)
    - PDF text    → PyMuPDF direct text extraction (per text page)
    - PDF scanned → DeepSeek vLLM OCR (per scanned page)
    - Image       → DeepSeek vLLM OCR
    """
    get_authorized_document(document_id, user, db)
    try:
        task_id, reused = await _doc_svc.submit_extraction_async(
            db, document_id, fairness_key=user.id
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return TaskSubmittedResponse(
        task_id=task_id,
        message="Tác vụ trích xuất đang chạy" if reused else "Đã gửi tác vụ trích xuất",
    )


@router.delete("/{document_id}/extract")
async def cancel_extraction(
    document_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Cancel extraction: stop Temporal if running, always free OPEN Task rows."""
    get_authorized_document(document_id, user, db)
    from services.task_manager import TaskManager

    cancelled_wf = await cancel_extraction_workflow(document_id)
    task = TaskManager.fail_latest_open(db, document_id, "EXTRACT", commit=False)
    if not cancelled_wf and task is None:
        raise HTTPException(status_code=409, detail="Không có tác vụ OCR đang chạy để hủy")
    db.commit()
    from config.capacity import SLOT_EXTRACT
    from services.pipeline.job_queue import kick_queue

    kick_queue(SLOT_EXTRACT)
    return {"cancelled": True, "document_id": document_id}


# ── List documents ──────────────────────────────────────────────────


@router.get("", response_model=DocumentListResponse)
def list_documents(
    page: int = Query(1, ge=1),
    limit: int = Query(50, ge=1, le=100),
    review_status: Optional[ReviewStatus] = Query(None, description="PENDING | APPROVED"),
    sync_status: Optional[SyncStatus] = Query(None, description="NOT_SYNCED | SYNCED"),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """
    List documents (paginated).

    ``review_status`` / ``sync_status`` filter the list — the library-sync page
    asks for ``review_status=APPROVED`` and, optionally, ``sync_status=SYNCED``.

    Visibility rules (services/document_access):
    - ADMIN    → sees all documents from all users
    - REVIEWER → sees every document owned by a LIBRARY-group account
    - MEMBER   → sees only their own documents

    Each item includes a `task_summary` dict with the latest status of each
    pipeline task (EXTRACT, TRANSLATE, SUMMARIZE, KEYWORDS, etc.).
    """
    import math

    repo = DocumentRepository(db)
    offset = (page - 1) * limit

    filters = {"review_status": review_status, "sync_status": sync_status}
    if user.role == "ADMIN":
        docs = repo.list(limit=limit, offset=offset, **filters)
        total = repo.count(**filters)
    elif user.role == REVIEWER:
        where = visible_documents(user)
        docs = repo.list(limit=limit, offset=offset, where=where, **filters)
        total = repo.count(where=where, **filters)
    else:
        docs = repo.list_for_user(user.id, limit=limit, offset=offset, **filters)
        total = repo.count_for_user(user.id, **filters)

    total_pages = math.ceil(total / limit) if total > 0 else 1

    # Build task summary for each document in one batch query
    doc_ids = [d.id for d in docs]
    task_summary_map: dict[str, dict[str, str]] = {doc_id: {} for doc_id in doc_ids}
    if doc_ids:
        # Three columns, not whole rows: result / error / eta_estimator_state are large.
        tasks = (
            db.query(Task.document_id, Task.task_type, Task.status)
            .filter(Task.document_id.in_(doc_ids))
            .order_by(Task.created_at.asc())  # asc so latest overwrites earlier
            .all()
        )
        for t in tasks:
            # User-cancel is idle again — don't surface CANCELLED as a button label.
            if t.status == "CANCELLED":
                continue
            task_summary_map[t.document_id][t.task_type] = t.status

    items = [
        DocumentListItem(
            id=d.id,
            title=d.title,
            display_title=document_display_title(d),
            original_filename=d.original_filename,
            format=d.format,
            total_pages=d.total_pages,
            processing_status=d.processing_status,
            source_language=d.source_language,
            created_at=d.created_at.isoformat() if d.created_at else None,
            **review_fields(d),
            digest_length=normalize_digest_length(getattr(d, "digest_length", None)),
            task_summary=task_summary_map.get(d.id) or None,
        )
        for d in docs
    ]
    return DocumentListResponse(
        items=items,
        total=total,
        page=page,
        limit=limit,
        total_pages=total_pages,
    )


# ── Get document detail ─────────────────────────────────────────────


@router.get("/{document_id}", response_model=DocumentDetailResponse)
def get_document(
    document_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """
    Get document metadata.

    Access rules: users can only access their own documents.
    ADMIN can access any document.
    """
    doc = get_authorized_document(document_id, user, db)
    return DocumentDetailResponse(
        id=doc.id,
        title=doc.title,
        display_title=document_display_title(doc),
        original_filename=doc.original_filename,
        source_language=doc.source_language,
        format=doc.format,
        file_type=doc.file_type,
        total_pages=doc.total_pages,
        processing_status=doc.processing_status,
        user_id=doc.user_id,
        created_at=doc.created_at.isoformat() if doc.created_at else None,
        updated_at=doc.updated_at.isoformat() if doc.updated_at else None,
        **review_fields(doc),
        digest_length=normalize_digest_length(getattr(doc, "digest_length", None)),
        ocr_quality=DocumentRepository(db).page_quality_summary(doc.id),
    )


# ── Get document text (OCR / normalized) ────────────────────────────


@router.get("/{document_id}/text", response_model=DocumentTextResponse)
def get_document_text(
    document_id: str,
    preview_pages: Optional[int] = Query(
        None,
        ge=1,
        description="If set, return only the first N pages of text (preview mode).",
    ),
    page_from: int = Query(
        1,
        ge=1,
        description="With preview_pages, return pages page_from … page_from+N-1.",
    ),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Get OCR and/or normalized text for a document (own docs only; admin can access all)."""
    from datetime import datetime

    from utils.content_storage import read_text_field
    from utils.preview_cache import preview_cache
    from utils.preview_text import (
        PreviewSource,
        page_range,
        preview_flat_text,
        preview_from_page_markdown,
    )
    from utils.text_assembly import assemble_ocr_from_pages

    doc = get_authorized_document(document_id, user, db)
    repo = DocumentRepository(db)
    if preview_pages:
        # A page window reads the text blobs only on a preview-cache miss.
        dt = repo.get_digitized_text(document_id, load_blobs=False)
    else:
        dt = repo.get_digitized_text(document_id)
    if not dt:
        return DocumentTextResponse(document_id=document_id)

    truncated = False
    past_end = False

    if preview_pages:
        # Preview mode: fetch only the pages actually needed instead of every
        # page in the document, so response time doesn't scale with the
        # document's total page count.
        total_pages = repo.count_pages(document_id)
        past_end = bool(total_pages) and page_from > total_pages
        if not total_pages or past_end:
            pages = []
        elif page_from > 1:
            pages = repo.get_pages(document_id, limit=preview_pages, offset=page_from - 1)
        else:
            pages = repo.get_pages(document_id, limit=preview_pages)
    else:
        pages = repo.get_pages(document_id)
        total_pages = len(pages) if pages else None

    if pages:
        if preview_pages:
            # `pages` is already limited to `preview_pages` rows via SQL —
            # join them as-is rather than re-slicing.
            ocr_content, _, _ = preview_from_page_markdown(pages, None, field="markdown_content")
            truncated = total_pages is not None and (page_from > 1 or len(pages) < total_pages)
        else:
            ocr_content = assemble_ocr_from_pages(pages)
    elif past_end:
        ocr_content, truncated = "", True
    else:
        ocr_content = read_text_field(inline=dt.ocr_content, key=dt.ocr_content_key)
        if preview_pages:
            ocr_content, ocr_trunc = preview_flat_text(
                ocr_content, preview_pages, page_from=page_from
            )
            truncated = truncated or ocr_trunc

    def read_normalized() -> str:
        return read_text_field(
            inline=dt.normalized_content,
            key=dt.normalized_content_key,
        )

    if preview_pages:
        # An offloaded text is rewritten under the same key on re-OCR, leaving
        # this row untouched; the document's updated_at still moves then.
        version = (
            (dt.updated_at, dt.normalized_content_key, doc.updated_at)
            if isinstance(dt.updated_at, datetime)
            else None
        )
        normalized = preview_cache.get_or_load(
            ("normalized", dt.id), version, lambda: PreviewSource.from_text(read_normalized())
        )
        full_normalized = normalized.text or ocr_content
    else:
        full_normalized = read_normalized() or ocr_content

    if past_end:
        normalized_content = ""
    elif preview_pages:
        if normalized.text:
            normalized_content, norm_trunc = normalized.window(preview_pages, page_from)
        else:
            normalized_content, norm_trunc = preview_flat_text(
                full_normalized, preview_pages, page_from=page_from
            )
        truncated = truncated or norm_trunc
    else:
        normalized_content = full_normalized

    first_page, last_page = page_range(page_from, preview_pages, total_pages or None)
    return DocumentTextResponse(
        document_id=document_id,
        ocr_content=ocr_content,
        normalized_content=normalized_content,
        truncated=truncated,
        total_pages=total_pages,
        page_from=first_page,
        page_to=last_page,
    )


# ── Export cache status ─────────────────────────────────────────────


@router.get("/{document_id}/exports/status")
def export_cache_status(
    document_id: str,
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    """Report which download exports are already cached in MinIO (fast download)."""
    get_authorized_document(document_id, _user, db)
    return export_service.export_cache_status(db, document_id)


# ── Download OCR / normalized text as file ──────────────────────────


@router.get("/{document_id}/text/download")
async def download_document_text(
    document_id: str,
    request: Request,
    type: str = Query("ocr", pattern="^(ocr|normalized)$"),
    mode: str = Query(
        "auto",
        pattern="^(auto|markdown|spatial|plain)$",
        description="auto=layout PDF or spatial DOCX when elements exist; spatial=force spatial DOCX; markdown/plain=flat text",
    ),
    format: str = Query(
        "docx",
        pattern="^(docx|pdf)$",
        description="docx=Word (spatial reflow); pdf=layout-faithful PDF when elements exist",
    ),
    source: str = Query(
        "auto",
        pattern="^(auto|original|extracted)$",
        description="auto=original file for docx/doc, extracted export for pdf/image; "
        "original=uploaded file; extracted=build docx from digitized text",
    ),
    pdf_mode: str = Query(
        "auto",
        pattern="^(auto|facsimile|clean|reflow|layout)$",
        description="PDF only: auto=facsimile (searchable scan) or reflow; "
        "facsimile=page image + hidden text; clean=inpaint + visible OCR; reflow=readable text PDF",
    ),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """
      Download document text or the original uploaded file from MinIO.

    - DOCX / DOC: default (`source=auto`) returns the **original uploaded file**.
    - PDF / image: default builds a structured .docx from extracted/OCR text (cached in MinIO).
    """
    from utils.file_download import is_native_word_document

    doc = await asyncio.to_thread(get_authorized_document, document_id, user, db)

    try:
        key, filename, media_type, data = await asyncio.to_thread(
            export_service.get_or_build_ocr_export,
            db,
            doc,
            content_type=type,
            mode=mode,
            fmt=format,
            source=source,
            pdf_mode=pdf_mode,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        msg = str(exc)
        if msg.startswith("No ") and ("found" in msg or "available" in msg):
            raise HTTPException(status_code=404, detail=msg) from exc
        logger.exception("Text export failed for %s (%s/%s)", doc.id, type, format)
        raise HTTPException(status_code=500, detail=f"Export failed: {msg}") from exc
    except Exception as exc:
        logger.exception("Text export failed for %s (%s/%s)", doc.id, type, format)
        raise HTTPException(status_code=500, detail=f"Export failed: {exc}") from exc

    if source in ("auto", "original") and is_native_word_document(doc.format) and format == "docx":
        download_name = doc.original_filename or filename
    else:
        download_name = filename

    if data is not None:
        export_service.schedule_export_put(key, data, content_type=media_type)
        return build_bytes_file_response(data, download_name, media_type)

    return await asyncio.to_thread(
        build_stored_file_response,
        key,
        download_name=download_name,
        content_type=media_type,
        range_header=request.headers.get("range"),
    )


# ── One page of the OCR PDF for the result viewer ───────────────────


@router.get("/{document_id}/text/pages/{page_number}/view")
def view_document_text_page(
    document_id: str,
    page_number: int = Path(..., ge=1),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Page ``page_number`` of the default OCR PDF download as a 1-page inline PDF.

    404: no such page / no OCR yet. 409: no page layout (Word source, text-only export).
    """
    doc = get_authorized_document(document_id, user, db)
    try:
        data = export_service.ocr_page_pdf(db, doc, page_number)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PageViewUnavailable as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return Response(
        content=data,
        media_type="application/pdf",
        headers={"Content-Disposition": f'inline; filename="ocr_page_{page_number:04d}.pdf"'},
    )


# ── Upload corrected OCR / text ──────────────────────────────────────


@router.post("/{document_id}/text/upload", response_model=DocumentTextResponse)
async def upload_document_text(
    document_id: str,
    file: UploadFile = File(..., description="Corrected document text as .txt or .docx"),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """
    Override the extracted/OCR text by uploading a corrected .txt or .docx file.
    Writes to normalized_content (the cleaned text used by all downstream pipeline steps).
    """
    get_authorized_document(document_id, user, db)
    repo = DocumentRepository(db)
    if not repo.get_digitized_text(document_id):
        raise HTTPException(
            status_code=409,
            detail="No extracted text exists yet. Run /extract first, then upload your correction.",
        )

    text = await extract_text_from_upload(file)
    dt = repo.update_digitized_text(document_id, text)
    export_service.invalidate_ocr_exports(document_id)
    return DocumentTextResponse(
        document_id=document_id,
        ocr_content=dt.ocr_content,
        normalized_content=dt.normalized_content,
    )


# ── Get pages with markdown ─────────────────────────────────────────


@router.get("/{document_id}/pages", response_model=list[PageListItem])
def get_document_pages(
    document_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Get all pages for a document (own docs only; admin can access all)."""
    get_authorized_document(document_id, user, db)
    repo = DocumentRepository(db)
    pages = repo.get_pages(document_id)
    return [
        PageListItem(
            id=p.id,
            page_number=p.page_number,
            markdown_content=p.markdown_content,
            image_width=p.image_width,
            image_height=p.image_height,
            ocr_quality=p.ocr_quality,
        )
        for p in pages
    ]


@router.get("/{document_id}/pages/{page_number}/image")
def get_page_image(
    document_id: str,
    page_number: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Stream a page scan image from MinIO (fallback: legacy base64 in DB)."""
    import base64

    from services.object_storage import get_object_storage

    get_authorized_document(document_id, user, db)
    page = DocumentRepository(db).get_page(document_id, page_number)
    if not page:
        raise HTTPException(status_code=404, detail="Page not found")

    if page.image_key:
        storage = get_object_storage()
        if storage.exists(page.image_key):
            return build_stored_file_response(
                page.image_key,
                download_name=f"page_{page_number:04d}.jpg",
                content_type="image/jpeg",
                range_header=request.headers.get("range"),
            )

    if page.image_base64:
        data = base64.b64decode(page.image_base64)
        from fastapi.responses import Response

        return Response(content=data, media_type="image/jpeg")

    raise HTTPException(status_code=404, detail="No image available for this page")


# ── Get layout elements ─────────────────────────────────────────────


@router.get("/{document_id}/elements", response_model=list[ElementListItem])
def get_document_elements(
    document_id: str,
    label: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Get layout elements (bounding boxes) for a document (own docs only; admin can access all)."""
    get_authorized_document(document_id, user, db)
    repo = DocumentRepository(db)
    elements = repo.get_elements(document_id, label=label)
    result = []
    for elem in elements:
        result.append(
            ElementListItem(
                id=elem.id,
                label=elem.label,
                text_content=elem.text_content,
                bbox={
                    "x1": elem.bbox_x1,
                    "y1": elem.bbox_y1,
                    "x2": elem.bbox_x2,
                    "y2": elem.bbox_y2,
                },
                bbox_normalized=(
                    {
                        "x1": elem.bbox_norm_x1,
                        "y1": elem.bbox_norm_y1,
                        "x2": elem.bbox_norm_x2,
                        "y2": elem.bbox_norm_y2,
                    }
                    if elem.bbox_norm_x1 is not None
                    else None
                ),
                page_number=elem.page.page_number if elem.page else None,
                page_id=elem.page_id,
                sequence_order=elem.sequence_order,
                has_crop_image=bool(elem.crop_image_key or elem.crop_image_base64),
            )
        )
    return result


# ── Delete document ─────────────────────────────────────────────────


@router.delete("/{document_id}", status_code=204)
async def delete_document(
    document_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """
    Permanently delete a document and all its related data (pages, OCR text,
    translations, summaries, keywords, research directions, tasks).

    Access: ADMIN can delete any document; regular users can only delete their own.
    The uploaded file on disk is also removed.
    """
    repo = DocumentRepository(db)
    doc = get_authorized_document(document_id, user, db)

    # Kill running Temporal workflows FIRST — otherwise OCR keeps burning
    # GPU on a nonexistent document and digest/translation wait-gates orphan.
    await terminate_document_workflows(document_id)

    export_service.invalidate_document(document_id)
    await asyncio.to_thread(delete_document_cascade, document_id)

    from config.capacity import SLOT_DIGEST, SLOT_EXTRACT, SLOT_TRANSLATE
    from services.pipeline.job_queue import kick_queue

    kick_queue(SLOT_EXTRACT)
    kick_queue(SLOT_TRANSLATE)
    kick_queue(SLOT_DIGEST)
