"""
Search service.

Full-text search across documents, text content, keywords, and translations.
Returns the same item shape as GET /api/v2/documents (DocumentListItem).
"""

from functools import reduce
from typing import List, Optional, Set, Tuple

from sqlalchemy import and_, func, literal_column, or_
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlalchemy.orm import Session, load_only

from data.db_models import (
    DigitizedText,
    Document,
    DocumentKeyword,
    Keyword,
    Task,
    Translation,
)
from data.search_vectors import space_han
from services.document_review_service import review_fields
from utils.digest_format import document_display_title


class SearchService:
    """Full-text search across the document library."""

    def search(
        self,
        db: Session,
        query: str,
        search_in: Optional[List[str]] = None,
        language: Optional[str] = None,
        limit: int = 20,
        offset: int = 0,
        user_id: Optional[str] = None,
        is_admin: bool = False,
        review_status: Optional[str] = None,
        sync_status: Optional[str] = None,
        scope=None,
    ) -> dict:
        """
        Search across specified fields.

        *search_in* can include: ``title``, ``content``, ``keywords``, ``translations``.
        Defaults to all four. ``review_status`` / ``sync_status`` narrow every field's
        matches (the library-sync page: approved, optionally only synced).
        ``scope`` is the caller's visibility filter on ``Document``
        (services/document_access.visible_documents); without it a non-admin
        sees only ``user_id``'s own documents.

        Returns ``{"items": [...], "total": int, "query": str}`` where each item
        matches ``DocumentListItem`` (+ optional ``snippet``, ``match_field``).
        """
        if not query or not query.strip():
            return {"items": [], "total": 0, "query": query}

        if search_in is None:
            search_in = ["title", "content", "keywords", "translations"]

        pattern = f"%{query}%"
        matches: List[Tuple[str, str, str]] = []  # (doc_id, snippet, match_field)
        seen_ids: Set[str] = set()
        if scope is None and not is_admin and user_id:
            scope = Document.user_id == user_id
        visible_ids = self._visible_doc_ids(db, scope)
        is_postgres = db.get_bind().dialect.name == "postgresql"

        def _allow(doc_id: str) -> bool:
            return visible_ids is None or doc_id in visible_ids

        # 1. Title search
        if "title" in search_in:
            # The list shows the book's own title; Document.title is the filename stem.
            book_title = Document.bibliographic_metadata["title_display"].as_string()
            q = db.query(Document).filter(
                or_(Document.title.ilike(pattern), book_title.ilike(pattern))
            )
            if scope is not None:
                q = q.filter(scope)
            for d in q.all():
                if d.id not in seen_ids and _allow(d.id):
                    matches.append((d.id, d.title, "title"))
                    seen_ids.add(d.id)

        # 2. Content search (normalized text preferred; Postgres FTS when available)
        if "content" in search_in:
            dt_q = (
                db.query(DigitizedText)
                .options(
                    load_only(
                        DigitizedText.document_id,
                        DigitizedText.normalized_content,
                        DigitizedText.normalized_content_key,
                    )
                )
                .join(Document, DigitizedText.document_id == Document.id)
            )
            dt_q = dt_q.filter(
                self._word_match(
                    "digitized_texts.normalized_content_tsv",
                    "digitized_texts.normalized_offloaded_tsv",
                    DigitizedText.normalized_content,
                    query,
                    is_postgres,
                )
            )
            if scope is not None:
                dt_q = dt_q.filter(scope)
            for dt in dt_q.limit(limit + offset + 50).all():
                if dt.document_id in seen_ids:
                    continue
                from utils.content_storage import read_text_field

                text = read_text_field(
                    inline=dt.normalized_content,
                    key=dt.normalized_content_key,
                )
                snippet = self._extract_snippet(text, query)
                matches.append((dt.document_id, snippet, "content"))
                seen_ids.add(dt.document_id)

        # 3. Keyword search
        if "keywords" in search_in:
            kw_q = (
                db.query(DocumentKeyword, Keyword, Document)
                .join(Keyword, DocumentKeyword.keyword_id == Keyword.id)
                .join(Document, DocumentKeyword.document_id == Document.id)
                .filter(Keyword.keyword_name.ilike(pattern))
            )
            if scope is not None:
                kw_q = kw_q.filter(scope)
            for assoc, kw, doc in kw_q.all():
                if doc.id in seen_ids:
                    continue
                matches.append(
                    (
                        doc.id,
                        f"Keyword: {kw.keyword_name} (weight: {assoc.weight:.2f})",
                        "keywords",
                    )
                )
                seen_ids.add(doc.id)

        # 4. Translation search
        if "translations" in search_in:
            trans_q = (
                db.query(Translation)
                .options(
                    load_only(
                        Translation.document_id,
                        Translation.translated_content,
                        Translation.translated_content_key,
                    )
                )
                .join(Document, Translation.document_id == Document.id)
                .filter(
                    self._word_match(
                        "translations.translated_content_tsv",
                        "translations.translated_offloaded_tsv",
                        Translation.translated_content,
                        query,
                        is_postgres,
                    )
                )
            )
            if scope is not None:
                trans_q = trans_q.filter(scope)
            if language:
                trans_q = trans_q.filter(Translation.target_language == language)
            for t in trans_q.limit(limit + offset + 50).all():
                if t.document_id in seen_ids:
                    continue
                from utils.content_storage import read_text_field

                text = read_text_field(inline=t.translated_content, key=t.translated_content_key)
                snippet = self._extract_snippet(text, query)
                matches.append((t.document_id, snippet, "translations"))
                seen_ids.add(t.document_id)

        if review_status or sync_status:
            status_q = db.query(Document.id)
            if review_status:
                status_q = status_q.filter(Document.review_status == review_status)
            if sync_status:
                status_q = status_q.filter(Document.sync_status == sync_status)
            wanted = {row[0] for row in status_q.all()}
            matches = [m for m in matches if m[0] in wanted]

        total = len(matches)
        page_matches = matches[offset : offset + limit]
        items = self._build_list_items(db, page_matches)

        return {"items": items, "total": total, "query": query}

    @staticmethod
    def _word_match(
        tsv_column: str, offloaded_tsv_column: str, text_column, query: str, is_postgres: bool
    ):
        """Postgres: words in the stored tsvector column (GIN; never re-parses the
        text, even on a seq scan). Each whitespace piece is a phrase, Han characters
        spaced like the index so they must be adjacent; pieces are ANDed. Text
        offloaded to MinIO (inline NULL) matches its app-written column instead.
        Elsewhere (SQLite tests): substring ILIKE."""
        if is_postgres:
            phrases = [func.phraseto_tsquery("simple", space_han(p)) for p in query.split()]
            tsquery = reduce(lambda a, b: a.op("&&")(b), phrases)
            inline = literal_column(tsv_column, type_=TSVECTOR).op("@@")(tsquery)
            offloaded = literal_column(offloaded_tsv_column, type_=TSVECTOR).op("@@")(tsquery)
            return or_(inline, and_(text_column.is_(None), offloaded))
        return text_column.ilike(f"%{query}%")

    @staticmethod
    def _visible_doc_ids(db: Session, scope) -> Optional[Set[str]]:
        """Return None when all documents are visible (admin), else allowed doc IDs."""
        if scope is None:
            return None
        rows = db.query(Document.id).filter(scope).all()
        return {row[0] for row in rows}

    @staticmethod
    def _build_list_items(db: Session, matches: List[Tuple[str, str, str]]) -> List[dict]:
        """Hydrate match tuples into DocumentListItem-compatible dicts."""
        if not matches:
            return []

        doc_ids = [doc_id for doc_id, _, _ in matches]
        docs = db.query(Document).filter(Document.id.in_(doc_ids)).all()
        doc_map = {d.id: d for d in docs}

        task_summary_map: dict[str, dict[str, str]] = {doc_id: {} for doc_id in doc_ids}
        tasks = (
            db.query(Task)
            .filter(Task.document_id.in_(doc_ids))
            .order_by(Task.created_at.asc())
            .all()
        )
        for t in tasks:
            if t.status == "CANCELLED":
                continue
            task_summary_map[t.document_id][t.task_type] = t.status

        items: List[dict] = []
        for doc_id, snippet, match_field in matches:
            d = doc_map.get(doc_id)
            if not d:
                continue
            items.append(
                {
                    "id": d.id,
                    "title": d.title,
                    "display_title": document_display_title(d),
                    "original_filename": d.original_filename,
                    "format": d.format,
                    "total_pages": d.total_pages,
                    "processing_status": d.processing_status,
                    "source_language": d.source_language,
                    "created_at": d.created_at.isoformat() if d.created_at else None,
                    **review_fields(d),
                    "task_summary": task_summary_map.get(d.id) or None,
                    "snippet": snippet,
                    "match_field": match_field,
                }
            )
        return items

    @staticmethod
    def _extract_snippet(text: str, query: str, context: int = 100) -> str:
        """Extract a short snippet around the first occurrence of *query*."""
        lower_text = text.lower()
        idx = lower_text.find(query.lower())
        if idx == -1:
            return text[:200] + ("..." if len(text) > 200 else "")
        start = max(0, idx - context)
        end = min(len(text), idx + len(query) + context)
        snippet = text[start:end]
        if start > 0:
            snippet = "..." + snippet
        if end < len(text):
            snippet = snippet + "..."
        return snippet
