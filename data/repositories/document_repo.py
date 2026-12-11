"""
Document repository — all DB queries for Document, Page, LayoutElement, DigitizedText.
"""

from typing import List, Optional

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session, defer, joinedload

from core.constants import SCAN_LIKE_PAGE_TYPES
from data.db_models import (
    DigitizedText,
    Document,
    DocumentKeyword,
    DocumentResearchDirection,
    KeywordExtraction,
    LayoutElement,
    MainContent,
    Page,
    ResearchExtraction,
    Summary,
    Task,
    Translation,
    TreeIndex,
    TreeNode,
)
from data.search_vectors import sync_search_chunks

# Digest-side JSON a document listing never shows (termbase alone reaches 40 KB).
_LIST_DEFERRED = (
    defer(Document.termbase),
    defer(Document.domain_profile),
    defer(Document.quality_report),
    defer(Document.usage_scope),
    defer(Document.digest_admin),
)


class DocumentRepository:
    """CRUD + query methods for Document aggregate. No business logic."""

    def __init__(self, db: Session):
        self.db = db

    # ── Document ────────────────────────────────────────────────────

    def get(self, document_id: str) -> Optional[Document]:
        """Return document by ID or None."""
        return self.db.query(Document).filter(Document.id == document_id).first()

    def _query(self, review_status: Optional[str], sync_status: Optional[str], where=None):
        q = self.db.query(Document)
        if where is not None:
            q = q.filter(where)
        if review_status:
            q = q.filter(Document.review_status == review_status)
        if sync_status:
            q = q.filter(Document.sync_status == sync_status)
        return q

    def list(
        self,
        limit: int = 50,
        offset: int = 0,
        review_status: Optional[str] = None,
        sync_status: Optional[str] = None,
        where=None,
    ) -> List[Document]:
        """Paginated list of documents, newest first; ``where`` narrows it (default: ALL)."""
        return (
            self._query(review_status, sync_status, where)
            .options(*_LIST_DEFERRED)
            .order_by(Document.created_at.desc())
            .limit(limit)
            .offset(offset)
            .all()
        )

    def count(
        self,
        review_status: Optional[str] = None,
        sync_status: Optional[str] = None,
        where=None,
    ) -> int:
        """Total count of documents; ``where`` narrows it (default: ALL)."""
        return self._query(review_status, sync_status, where).count()

    def list_for_user(
        self,
        user_id: str,
        limit: int = 50,
        offset: int = 0,
        review_status: Optional[str] = None,
        sync_status: Optional[str] = None,
    ) -> List[Document]:
        """Paginated list of documents belonging to a specific user, newest first."""
        return (
            self._query(review_status, sync_status)
            .options(*_LIST_DEFERRED)
            .filter(Document.user_id == user_id)
            .order_by(Document.created_at.desc())
            .limit(limit)
            .offset(offset)
            .all()
        )

    def count_for_user(
        self,
        user_id: str,
        review_status: Optional[str] = None,
        sync_status: Optional[str] = None,
    ) -> int:
        """Total count of documents belonging to a specific user."""
        return (
            self._query(review_status, sync_status).filter(Document.user_id == user_id).count()
        )

    def delete_cascade(self, document_id: str) -> bool:
        """Bulk-delete a document and all related rows (fast path for large OCR docs)."""
        self._delete_related_rows(document_id)
        result = self.db.execute(delete(Document).where(Document.id == document_id))
        self.db.commit()
        return result.rowcount > 0

    def clear_extraction_artifacts(self, document_id: str) -> None:
        """Remove pages, layout, digitized text, and tree data without deleting the document."""
        self._delete_extraction_artifacts(document_id)
        self.db.commit()

    def _delete_extraction_artifacts(self, document_id: str) -> None:
        page_ids = select(Page.id).where(Page.document_id == document_id)
        tree_index_ids = select(TreeIndex.id).where(TreeIndex.document_id == document_id)

        self.db.execute(delete(LayoutElement).where(LayoutElement.page_id.in_(page_ids)))
        self.db.execute(delete(Page).where(Page.document_id == document_id))
        self.db.execute(delete(TreeNode).where(TreeNode.tree_index_id.in_(tree_index_ids)))
        self.db.execute(delete(TreeIndex).where(TreeIndex.document_id == document_id))
        self.db.execute(delete(DigitizedText).where(DigitizedText.document_id == document_id))

    def _delete_related_rows(self, document_id: str) -> None:
        self._delete_extraction_artifacts(document_id)
        self.db.execute(delete(Translation).where(Translation.document_id == document_id))
        self.db.execute(delete(Summary).where(Summary.document_id == document_id))
        self.db.execute(delete(MainContent).where(MainContent.document_id == document_id))
        self.db.execute(delete(DocumentKeyword).where(DocumentKeyword.document_id == document_id))
        self.db.execute(
            delete(KeywordExtraction).where(KeywordExtraction.document_id == document_id)
        )
        self.db.execute(
            delete(DocumentResearchDirection).where(
                DocumentResearchDirection.document_id == document_id
            )
        )
        self.db.execute(
            delete(ResearchExtraction).where(ResearchExtraction.document_id == document_id)
        )
        self.db.execute(delete(Task).where(Task.document_id == document_id))

    # ── DigitizedText ───────────────────────────────────────────────

    def get_digitized_text(
        self, document_id: str, *, load_blobs: bool = True
    ) -> Optional[DigitizedText]:
        """Return the (first) DigitizedText row for a document, or None.

        ``load_blobs=False`` leaves the inline text columns unloaded until read.
        """
        query = self.db.query(DigitizedText)
        if not load_blobs:
            query = query.options(
                defer(DigitizedText.ocr_content), defer(DigitizedText.normalized_content)
            )
        return query.filter(DigitizedText.document_id == document_id).first()

    def update_digitized_text(self, document_id: str, content: str) -> Optional[DigitizedText]:
        """Overwrite normalized_content with user-uploaded correction."""
        dt = self.get_digitized_text(document_id)
        if dt:
            dt.normalized_content = content
            dt.text_overridden = True
            sync_search_chunks(self.db, dt)
            self.db.commit()
            self.db.refresh(dt)
        return dt

    # ── Pages ───────────────────────────────────────────────────────

    def get_pages(
        self, document_id: str, limit: Optional[int] = None, offset: int = 0
    ) -> List[Page]:
        """Return pages for a document ordered by page number.

        Pass `limit` (and `offset` to skip the first pages) to fetch only a
        window of pages (preview mode) instead of loading the whole document.
        """
        query = (
            self.db.query(Page).filter(Page.document_id == document_id).order_by(Page.page_number)
        )
        if offset:
            query = query.offset(offset)
        if limit:
            query = query.limit(limit)
        return query.all()

    def get_page(self, document_id: str, page_number: int) -> Optional[Page]:
        """One page by its number, without loading the rest of the document."""
        return (
            self.db.query(Page)
            .filter(Page.document_id == document_id, Page.page_number == page_number)
            .first()
        )

    def count_pages(self, document_id: str) -> int:
        """Cheap page count for export routing."""
        return int(
            self.db.query(func.count(Page.id)).filter(Page.document_id == document_id).scalar() or 0
        )

    def count_scanned_pages(self, document_id: str) -> Optional[int]:
        """Return scanned-page count when extraction stored page_type; else None."""
        rows = self.db.query(Page.page_type).filter(Page.document_id == document_id).all()
        if not rows:
            return None
        types = [r[0] for r in rows]
        if all(t is None for t in types):
            return None
        return sum(1 for t in types if t in SCAN_LIKE_PAGE_TYPES)

    def set_page_ocr_quality(self, document_id: str, page_number: int, quality) -> None:
        """Stamp one page's ``ocr_quality`` flag (commit is the caller's)."""
        self.db.query(Page).filter(
            Page.document_id == document_id, Page.page_number == page_number
        ).update({Page.ocr_quality: quality}, synchronize_session=False)

    def page_quality_summary(self, document_id: str) -> dict:
        """Pages per ``ocr_quality`` flag (NULL → ``unknown``) and the page numbers
        worth re-OCRing: ink but no text (``empty_text``) or still ``degenerate``."""
        rows = (
            self.db.query(Page.ocr_quality, func.count(Page.id))
            .filter(Page.document_id == document_id)
            .group_by(Page.ocr_quality)
            .all()
        )
        reocr = (
            self.db.query(Page.page_number)
            .filter(
                Page.document_id == document_id,
                Page.ocr_quality.in_(("empty_text", "degenerate")),
            )
            .order_by(Page.page_number)
            .all()
        )
        return {
            "counts": {(flag or "unknown"): int(n) for flag, n in rows},
            "reocr_pages": [r[0] for r in reocr],
        }

    # ── Layout elements ─────────────────────────────────────────────

    def count_elements(self, document_id: str, label: Optional[str] = None) -> int:
        """Return layout element count for a document (cheap pre-check)."""
        query = (
            self.db.query(func.count(LayoutElement.id))
            .join(Page)
            .filter(Page.document_id == document_id)
        )
        if label:
            query = query.filter(LayoutElement.label == label)
        return int(query.scalar() or 0)

    def get_elements(self, document_id: str, label: Optional[str] = None) -> List[LayoutElement]:
        """Return layout elements for a document, optionally filtered by label."""
        query = (
            self.db.query(LayoutElement)
            .join(Page)
            .filter(Page.document_id == document_id)
            .options(joinedload(LayoutElement.page))
        )
        if label:
            query = query.filter(LayoutElement.label == label)
        return query.order_by(Page.page_number, LayoutElement.sequence_order).all()


def delete_document_cascade(document_id: str) -> bool:
    """Thread-safe document delete using a fresh DB session."""
    from data.database import get_db_manager

    db_manager = get_db_manager()
    with db_manager.session() as db:
        repo = DocumentRepository(db)
        if not repo.get(document_id):
            return False
        repo.delete_cascade(document_id)
        return True
