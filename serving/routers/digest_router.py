"""
Digest endpoints.

POST /api/v2/documents/{id}/digest          → assemble + return JSON
GET  /api/v2/documents/{id}/digest/download → assemble + return .docx file
GET  /api/v2/documents/{id}/digest/admin    → read "Thông tin quản trị CSDL"
PUT  /api/v2/documents/{id}/digest/admin    → set it
GET  /api/v2/documents/{id}/digest/termbase → domain profile + the term table
PUT  /api/v2/documents/{id}/digest/termbase → correct the term table
PATCH /api/v2/documents/{id}/digest         → correct digest fields by hand
"""

import asyncio

from fastapi import APIRouter, Body, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from api.dependencies import get_authorized_document, get_current_user, get_db
from data.db_models import Document, User
from services.digest_edit_service import DigestEditRefused, apply_digest_edit
from services.digest_renderer import DigestRenderer
from services.digest_service import DigestService, digest_to_dict
from services.export_service import export_service
from utils.digest_admin import normalize_digest_admin
from utils.doc_kind import DOC_KINDS, normalize_doc_kind, resolve_doc_kind
from utils.domain_profile import parse_termbase
from utils.file_download import build_bytes_file_response, build_stored_file_response

router = APIRouter(prefix="/api/v2/documents", tags=["digest"])

_digest_svc = DigestService()
_renderer = DigestRenderer()


# ── JSON preview ─────────────────────────────────────────────────────


@router.post("/{document_id}/digest")
async def get_digest(
    document_id: str,
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    """
    Assemble a digest from all existing DB results for this document.

    Returns a JSON representation of the digest.
    Missing sections are listed under the 'missing' key — run the
    relevant services first (summarize, main_content, keywords,
    research_directions) and call this endpoint again.
    """
    get_authorized_document(document_id, _user, db)
    try:
        digest = _digest_svc.assemble(db, document_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    return digest_to_dict(digest)


@router.patch("/{document_id}/digest")
async def edit_digest(
    document_id: str,
    body: dict = Body(
        ...,
        description=(
            "Any of: bibliographic (object, merged), abstract (string), chapters "
            "([{number,title_vi,title_original,content}]), keywords ([string | "
            "{keyword,display}]), usage_scope (object of string lists, merged), "
            "research_directions ([string]). A list replaces the stored list."
        ),
    ),
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    """Correct the digest by hand; returns the digest as it now assembles."""
    doc = get_authorized_document(document_id, _user, db)
    try:
        apply_digest_edit(db, doc, body)
    except DigestEditRefused as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    export_service.invalidate_digest_export(document_id)
    return digest_to_dict(_digest_svc.assemble(db, document_id))


# ── Admin block ──────────────────────────────────────────────────────


def _document_or_404(document_id: str, db: Session) -> Document:
    doc = db.query(Document).filter(Document.id == document_id).first()
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc


@router.get("/{document_id}/digest/admin")
async def get_digest_admin(
    document_id: str,
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    """Read the librarian-entered "Thông tin quản trị CSDL" block."""
    get_authorized_document(document_id, _user, db)
    return normalize_digest_admin(_document_or_404(document_id, db).digest_admin)


@router.put("/{document_id}/digest/admin")
async def set_digest_admin(
    document_id: str,
    body: dict = Body(..., description="reviewer / reviewer_approved / entry_date"),
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    """Set the admin block. Nothing derives these — they are entered by hand."""
    get_authorized_document(document_id, _user, db)
    doc = _document_or_404(document_id, db)

    try:
        cleaned = normalize_digest_admin(body)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    doc.digest_admin = cleaned
    db.commit()
    # The rendered digest is cached in MinIO by document id; leaving it in
    # place would keep serving the version with the block still empty.
    export_service.invalidate_digest_export(document_id)
    return cleaned


# ── Domain profile and termbase ──────────────────────────────────────


def _termbase_view(doc: Document) -> dict:
    rows = [
        {"src": src, "vi": term.get("vi", ""), "en": term.get("en", "")}
        for src, term in (doc.termbase or {}).items()
        if isinstance(term, dict)
    ]
    return {"domain_profile": doc.domain_profile or {}, "termbase": rows}


@router.get("/{document_id}/digest/termbase")
async def get_digest_termbase(
    document_id: str,
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    """The specialty the pipeline recognised and the Vietnamese term it fixed for each source term."""
    get_authorized_document(document_id, _user, db)
    return _termbase_view(_document_or_404(document_id, db))


@router.put("/{document_id}/digest/termbase")
async def set_digest_termbase(
    document_id: str,
    body: dict = Body(..., description='{"termbase": [{"src", "vi", "en"}]}'),
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    """Replace the term table. Applies the next time a stage (or the digest) is rerun."""
    get_authorized_document(document_id, _user, db)
    doc = _document_or_404(document_id, db)
    rows = body.get("termbase")
    if not isinstance(rows, list):
        raise HTTPException(status_code=400, detail="termbase must be a list of {src, vi, en}")

    doc.termbase = parse_termbase(rows)
    db.commit()
    export_service.invalidate_digest_export(document_id)
    return _termbase_view(doc)


# ── Document kind (book / kỷ yếu) ─────────────────────────────────────


@router.get("/{document_id}/digest/kind")
async def get_digest_kind(
    document_id: str,
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    """Thể loại đang áp dụng cho §2.1/§2.2, và nó đến từ đâu.

    `doc_kind_source`: `explicit` người dùng đặt · `detected` nhận diện được ·
    `default` không có tín hiệu nào, coi là sách.
    """
    get_authorized_document(document_id, _user, db)
    doc = _document_or_404(document_id, db)
    return {
        **resolve_doc_kind(doc.digest_doc_kind, title=doc.title or ""),
        "override": doc.digest_doc_kind,
        "allowed": list(DOC_KINDS),
    }


@router.put("/{document_id}/digest/kind")
async def set_digest_kind(
    document_id: str,
    body: dict = Body(..., description='{"doc_kind": "book" | "proceedings" | null}'),
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    """Ghi đè thể loại. `null` trả về chế độ tự nhận diện.

    Đổi thể loại không tự viết lại §2.2 — các mục đã được tóm tắt bằng prompt
    của thể loại cũ. Chạy lại `POST .../main-content` để sinh lại nội dung.
    """
    get_authorized_document(document_id, _user, db)
    doc = _document_or_404(document_id, db)

    try:
        kind = normalize_doc_kind(body.get("doc_kind"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    doc.digest_doc_kind = kind
    db.commit()
    export_service.invalidate_digest_export(document_id)
    return {
        **resolve_doc_kind(kind, title=doc.title or ""),
        "override": kind,
        "rerun_required": "POST /api/v2/documents/{id}/main-content",
    }


# ── DOCX download ─────────────────────────────────────────────────────


@router.get("/{document_id}/digest/download")
async def download_digest(
    document_id: str,
    format: str = Query("docx", pattern="^(docx|pdf)$"),
    db: Session = Depends(get_db),
    _user: User = Depends(get_current_user),
):
    """
    Assemble digest and return a formatted .docx or .pdf file for download
    (cached in MinIO).

    The file follows the official 'Mau Tong thuat Book' template.
    Sections that haven't been processed yet are left blank with a note.
    """
    get_authorized_document(document_id, _user, db)

    try:
        key, filename, media_type, data = await asyncio.to_thread(
            export_service.get_or_build_digest_export,
            db,
            document_id,
            format,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Digest export failed: {exc}") from exc

    if data is not None:
        export_service.schedule_export_put(key, data, content_type=media_type)
        return build_bytes_file_response(data, filename, media_type)

    return await asyncio.to_thread(
        build_stored_file_response, key, download_name=filename, content_type=media_type
    )
