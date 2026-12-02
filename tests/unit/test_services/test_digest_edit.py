"""A reviewer corrects the digest field by field; the assembled digest shows the edit."""

import uuid

import pytest

from data.db_models import (
    Document,
    DocumentKeyword,
    Keyword,
    MainContent,
    Summary,
)
from services.digest_edit_service import DigestEditRefused, apply_digest_edit
from services.digest_service import DigestService


@pytest.fixture
def doc(test_db_session):
    db = test_db_session
    d = Document(
        id=f"DOC_{uuid.uuid4().hex[:8]}",
        title="T",
        total_pages=100,
        processing_status="EXTRACTED",
        bibliographic_metadata={"title_display": "Cũ", "authors": "A", "publisher": "P"},
    )
    db.add(d)
    db.add(Summary(document_id=d.id, content="tóm tắt cũ", status="COMPLETED"))
    db.add(
        MainContent(
            document_id=d.id,
            status="COMPLETED",
            details={
                "doc_kind": "book",
                "chapters": [{"number": 1, "title_vi": "C1", "title_original": "", "content": "x"}],
            },
        )
    )
    kw = Keyword(keyword_name=f"old-{d.id}")
    db.add(kw)
    db.flush()
    db.add(DocumentKeyword(document_id=d.id, keyword_id=kw.id, weight=1.0))
    db.commit()
    return d


def _digest(db, doc):
    return DigestService().assemble(db, doc.id)


def test_abstract_is_replaced(test_db_session, doc):
    apply_digest_edit(test_db_session, doc, {"abstract": "tóm tắt mới"})
    assert _digest(test_db_session, doc).abstract == "tóm tắt mới"


def test_abstract_can_be_written_when_none_was_generated(test_db_session, doc):
    test_db_session.query(Summary).filter(Summary.document_id == doc.id).delete()
    test_db_session.commit()
    apply_digest_edit(test_db_session, doc, {"abstract": "viết tay"})
    assert _digest(test_db_session, doc).abstract == "viết tay"


def test_bibliographic_fields_merge(test_db_session, doc):
    apply_digest_edit(test_db_session, doc, {"bibliographic": {"publisher": "NXB Mới"}})
    bib = _digest(test_db_session, doc).bibliographic
    assert bib["publisher"] == "NXB Mới"
    assert bib["authors"] == "A"  # untouched


def test_chapters_are_replaced_and_doc_kind_kept(test_db_session, doc):
    chapters = [
        {"number": 1, "title_vi": "Mở đầu", "title_original": "Intro", "content": "a"},
        {"number": 2, "title_vi": "Kết luận", "title_original": "", "content": "b"},
    ]
    apply_digest_edit(test_db_session, doc, {"chapters": chapters})
    d = _digest(test_db_session, doc)
    assert [c.title_vi for c in d.chapters] == ["Mở đầu", "Kết luận"]
    mc = test_db_session.query(MainContent).filter(MainContent.document_id == doc.id).one()
    assert mc.details["doc_kind"] == "book"


def test_keywords_are_replaced_in_the_given_order(test_db_session, doc):
    apply_digest_edit(
        test_db_session,
        doc,
        {"keywords": [{"keyword": "đạn đạo", "display": "Đạn đạo (Ballistics)"}, {"keyword": "pháo"}]},
    )
    kws = _digest(test_db_session, doc).keywords
    assert [k.keyword for k in kws] == ["đạn đạo", "pháo"]
    assert kws[0].display == "Đạn đạo (Ballistics)"
    assert kws[1].display == "pháo"


def test_research_directions_and_usage_scope(test_db_session, doc):
    apply_digest_edit(
        test_db_session,
        doc,
        {
            "research_directions": ["Mô phỏng", "Thực nghiệm"],
            "usage_scope": {"undergraduate": ["Cơ khí"]},
        },
    )
    d = _digest(test_db_session, doc)
    assert [r.direction_name for r in d.research_directions] == ["Mô phỏng", "Thực nghiệm"]
    assert d.usage_scope["undergraduate"] == ["Cơ khí"]


def test_unknown_field_is_refused(test_db_session, doc):
    with pytest.raises(DigestEditRefused, match="nonsense"):
        apply_digest_edit(test_db_session, doc, {"nonsense": 1})


def test_wrong_type_is_refused(test_db_session, doc):
    with pytest.raises(DigestEditRefused, match="keywords"):
        apply_digest_edit(test_db_session, doc, {"keywords": "a, b"})
