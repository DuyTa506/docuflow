"""
Search service.

Full-text search across documents, text content, keywords, and translations.
Returns the same item shape as GET /api/v2/documents (DocumentListItem).
"""

import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, List, Optional, Set, Tuple, Union

from sqlalchemy import and_, false, func, or_, select
from sqlalchemy.orm import Session, load_only

from data.db_models import (
    DigitizedText,
    Document,
    DocumentKeyword,
    Keyword,
    SearchChunk,
    Task,
    Translation,
)
from data.search_vectors import query_pieces
from services.document_review_service import review_fields
from utils.content_storage import read_text_field
from utils.digest_format import document_display_title
from utils.preview_cache import PreviewCache

# Every content/translation text of the live library, with its lower-case form, is
# ~70 MB; a sweep over more than the budget would evict each entry before reuse.
SNIPPET_CACHE_MAX_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True)
class SnippetSource:
    """A searched text and its lower-case form: a snippet is then one find() away."""

    text: str
    lower: str
    nbytes: int

    @classmethod
    def from_text(cls, text: str) -> "SnippetSource":
        lower = text.lower()
        return cls(text=text, lower=lower, nbytes=sys.getsizeof(text) + sys.getsizeof(lower))


# Sibling of the preview cache, not a share of it: a translation preview may hold
# layout elements rather than the text, and search must not evict page previews.
snippet_cache = PreviewCache(SNIPPET_CACHE_MAX_BYTES)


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
        # (doc_id, snippet, match_field); a text snippet is built only if its row is on the page,
        # from the document's updated_at (part of the text's version, see _row_version)
        matches: List[Tuple[str, Union[str, Callable[[object], str]], str]] = []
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
                        DigitizedText.normalized_content_key,
                        DigitizedText.updated_at,
                    )
                )
                .join(Document, DigitizedText.document_id == Document.id)
            )
            dt_q = dt_q.filter(
                self._word_match(
                    DigitizedText.id,
                    SearchChunk.digitized_text_id,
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
                snippet = self._cached_snippet(
                    ("normalized", dt.id),
                    dt,
                    dt.normalized_content_key,
                    lambda dt=dt: read_text_field(
                        inline=dt.normalized_content, key=dt.normalized_content_key
                    ),
                    query,
                )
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
                        Translation.translated_content_key,
                        Translation.updated_at,
                    )
                )
                .join(Document, Translation.document_id == Document.id)
                .filter(
                    self._word_match(
                        Translation.id,
                        SearchChunk.translation_id,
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
                snippet = self._cached_snippet(
                    ("translation", t.id),
                    t,
                    t.translated_content_key,
                    lambda t=t: read_text_field(
                        inline=t.translated_content, key=t.translated_content_key
                    ),
                    query,
                )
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
        lazy_ids = [doc_id for doc_id, snippet, _ in page_matches if not isinstance(snippet, str)]
        if lazy_ids:
            # Not joined into the match queries: an extra column there changes their plan,
            # and with it the (unordered) order of the hits.
            doc_updated = dict(
                db.query(Document.id, Document.updated_at).filter(Document.id.in_(lazy_ids)).all()
            )
            page_matches = [
                (doc_id, s if isinstance(s, str) else s(doc_updated.get(doc_id)), field)
                for doc_id, s, field in page_matches
            ]
        items = self._build_list_items(db, page_matches)

        return {"items": items, "total": total, "query": query}

    @staticmethod
    def _row_version(row, key: Optional[str], doc_updated_at) -> Optional[tuple]:
        """The row's text version, as the text preview stamps it: an offloaded text is
        rewritten under the same key on re-OCR, leaving the row untouched, while the
        document's updated_at still moves. None (no stamp) means read, don't cache."""
        if not isinstance(row.updated_at, datetime):
            return None
        return (row.updated_at, key, doc_updated_at)

    @staticmethod
    def _cached_snippet(
        ident, row, key: Optional[str], read: Callable[[], str], query: str
    ) -> Callable[[object], str]:
        """A snippet builder taking the document's updated_at; the text is read (DB column
        or MinIO) once per row version."""

        def build(doc_updated_at) -> str:
            version = SearchService._row_version(row, key, doc_updated_at)
            source = snippet_cache.get_or_load(
                ident, version, lambda: SnippetSource.from_text(read())
            )
            return SearchService._extract_snippet(source.text, query, lower_text=source.lower)

        return build

    @staticmethod
    def _word_match(id_column, chunk_source_column, text_column, query: str, is_postgres: bool):
        """Postgres: the text has, for every whitespace piece, a chunk whose stored
        words (GIN; never re-parsed) hold the piece as a phrase, Han characters
        spaced like the index so they must be adjacent. Pieces may sit in different
        chunks: the AND is per text, as it was over the whole-text vector. Chunks
        cover inline and offloaded text alike. Elsewhere (SQLite tests): ILIKE."""
        if is_postgres:
            pieces = query_pieces(query)
            if not pieces:
                return false()
            return and_(
                *(
                    id_column.in_(
                        select(chunk_source_column).where(
                            SearchChunk.tsv.op("@@")(func.phraseto_tsquery("simple", piece))
                        )
                    )
                    for piece in pieces
                )
            )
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
    def _extract_snippet(
        text: str, query: str, context: int = 100, lower_text: Optional[str] = None
    ) -> str:
        """Extract a short snippet around the first occurrence of *query*.

        *lower_text* is ``text.lower()`` when the caller already has it."""
        if lower_text is None:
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
