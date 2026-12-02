"""A reviewer's corrections to the digest, written where the digest is assembled from.

Each field is optional; a field that is sent replaces the stored value (the
bibliographic block merges key by key). Lists keep the order they are sent in.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Union

from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy.orm import Session

from data.db_models import (
    Document,
    DocumentKeyword,
    DocumentResearchDirection,
    Keyword,
    MainContent,
    ResearchDirection,
    Summary,
)


class DigestEditRefused(ValueError):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ChapterEdit(_Strict):
    number: int
    title_vi: str = ""
    title_original: str = ""
    content: str = ""


class KeywordEdit(_Strict):
    keyword: str
    display: Optional[str] = None


class DigestEdit(_Strict):
    bibliographic: Optional[Dict[str, str]] = None
    abstract: Optional[str] = None
    chapters: Optional[List[ChapterEdit]] = None
    keywords: Optional[List[Union[KeywordEdit, str]]] = None
    usage_scope: Optional[Dict[str, List[str]]] = None
    research_directions: Optional[List[str]] = None


def _parse(body: dict) -> DigestEdit:
    try:
        return DigestEdit.model_validate(body)
    except ValidationError as exc:
        reasons = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or 'body'}: {e['msg']}" for e in exc.errors()
        )
        raise DigestEditRefused(reasons) from exc


def _rank(i: int, n: int) -> float:
    """Descending weights so the assembled digest keeps the order that was sent."""
    return round(1.0 - i / max(n, 1), 4)


def _latest(db: Session, model, document_id: str):
    return (
        db.query(model)
        .filter(model.document_id == document_id, model.status == "COMPLETED")
        .order_by(model.created_at.desc())
        .first()
    )


def _set_abstract(db: Session, doc: Document, text: str) -> None:
    row = _latest(db, Summary, doc.id)
    if row is None:
        db.add(Summary(document_id=doc.id, content=text, status="COMPLETED"))
    else:
        row.content = text


def _set_chapters(db: Session, doc: Document, chapters: List[ChapterEdit]) -> None:
    entries = [c.model_dump() for c in chapters]
    row = _latest(db, MainContent, doc.id)
    if row is None:
        db.add(MainContent(document_id=doc.id, status="COMPLETED", details={"chapters": entries}))
    else:
        # Reassign (not mutate) so SQLAlchemy sees the JSON change; other keys such
        # as doc_kind stay as the pipeline wrote them.
        row.details = {**(row.details or {}), "chapters": entries}


def _get_or_create(db: Session, model, column, name: str):
    row = db.query(model).filter(column == name).first()
    if row is None:
        row = model(**{column.key: name})
        if model is ResearchDirection:
            row.is_predefined = False
        db.add(row)
        db.flush()
    return row


def _set_keywords(db: Session, doc: Document, items: List[Union[KeywordEdit, str]]) -> None:
    items = [KeywordEdit(keyword=i) if isinstance(i, str) else i for i in items]
    items = [i for i in items if i.keyword.strip()]
    db.query(DocumentKeyword).filter(DocumentKeyword.document_id == doc.id).delete()
    seen = set()
    for i, item in enumerate(items):
        name = item.keyword.strip()
        kw = _get_or_create(db, Keyword, Keyword.keyword_name, name)
        if kw.id in seen:
            continue
        seen.add(kw.id)
        db.add(
            DocumentKeyword(
                document_id=doc.id,
                keyword_id=kw.id,
                weight=_rank(i, len(items)),
                display=(item.display or "").strip() or None,
            )
        )


def _set_directions(db: Session, doc: Document, names: List[str]) -> None:
    names = [n.strip() for n in names if n.strip()]
    db.query(DocumentResearchDirection).filter(
        DocumentResearchDirection.document_id == doc.id
    ).delete()
    seen = set()
    for i, name in enumerate(names):
        rd = _get_or_create(db, ResearchDirection, ResearchDirection.direction_name, name)
        if rd.id in seen:
            continue
        seen.add(rd.id)
        db.add(
            DocumentResearchDirection(
                document_id=doc.id, direction_id=rd.id, confidence=_rank(i, len(names))
            )
        )


def apply_digest_edit(db: Session, doc: Document, body: dict) -> None:
    edit = _parse(body)
    if edit.bibliographic is not None:
        doc.bibliographic_metadata = {**(doc.bibliographic_metadata or {}), **edit.bibliographic}
    if edit.abstract is not None:
        _set_abstract(db, doc, edit.abstract)
    if edit.chapters is not None:
        _set_chapters(db, doc, edit.chapters)
    if edit.keywords is not None:
        _set_keywords(db, doc, edit.keywords)
    if edit.usage_scope is not None:
        doc.usage_scope = {**(doc.usage_scope or {}), **edit.usage_scope}
    if edit.research_directions is not None:
        _set_directions(db, doc, edit.research_directions)
    db.commit()
