"""
Translation repository — queries for Translation model.
"""

from typing import List, Optional

from sqlalchemy.orm import Session, defer

from data.db_models import Translation
from data.search_vectors import sync_offloaded_vector


class TranslationRepository:
    """CRUD + query methods for Translation. No business logic."""

    def __init__(self, db: Session):
        self.db = db

    def get(
        self, translation_id: str, document_id: str, *, load_blobs: bool = True
    ) -> Optional[Translation]:
        """Return a single translation by ID scoped to a document.

        ``load_blobs=False`` leaves the MB-sized blobs unloaded until read.
        """
        query = self.db.query(Translation)
        if not load_blobs:
            query = query.options(
                defer(Translation.translated_content), defer(Translation.translated_elements)
            )
        return query.filter(
            Translation.id == translation_id,
            Translation.document_id == document_id,
        ).first()

    def list(self, document_id: str) -> List[Translation]:
        """Return one translation per target_language (most recent).

        The MB-sized blobs stay unloaded; a caller that needs one reads it lazily.
        """
        rows = (
            self.db.query(Translation)
            .options(defer(Translation.translated_content), defer(Translation.translated_elements))
            .filter(Translation.document_id == document_id)
            .order_by(Translation.target_language, Translation.created_at.desc())
            .all()
        )
        seen: set[str] = set()
        result: List[Translation] = []
        for row in rows:
            if row.target_language in seen:
                continue
            seen.add(row.target_language)
            result.append(row)
        return result

    def update(self, translation_id: str, document_id: str, content: str) -> Optional[Translation]:
        """Overwrite translated_content with user-uploaded correction."""
        t = (
            self.db.query(Translation)
            .filter(
                Translation.id == translation_id,
                Translation.document_id == document_id,
            )
            .first()
        )
        if t:
            t.translated_content = content
            t.translated_elements = None
            t.translated_file_path = None
            t.translation_mode = None
            t.status = "PENDING_REVIEW"
            sync_offloaded_vector(self.db, t)
            self.db.commit()
            self.db.refresh(t)
        return t
