"""DocumentRepository stores a page's OCR quality and sums it up per document."""

from data.db_models import Document, Page
from data.repositories.document_repo import DocumentRepository


def _seed(session, flags):
    session.add(Document(id="DOC_PQ", title="t", total_pages=len(flags)))
    session.add(Document(id="DOC_OTHER", title="o", total_pages=1))
    for number, flag in enumerate(flags, start=1):
        session.add(
            Page(
                id=f"PG_{number}",
                document_id="DOC_PQ",
                page_number=number,
                markdown_content="x",
                ocr_quality=flag,
            )
        )
    session.add(
        Page(
            id="PG_O",
            document_id="DOC_OTHER",
            page_number=1,
            markdown_content="",
            ocr_quality="empty_text",
        )
    )
    session.flush()


def test_set_page_ocr_quality_writes_only_that_page(test_db_session):
    _seed(test_db_session, [None, None])

    DocumentRepository(test_db_session).set_page_ocr_quality("DOC_PQ", 2, "blank")

    rows = dict(
        test_db_session.query(Page.page_number, Page.ocr_quality)
        .filter(Page.document_id == "DOC_PQ")
        .all()
    )
    assert rows == {1: None, 2: "blank"}


def test_summary_counts_flags_and_lists_pages_worth_re_ocr(test_db_session):
    _seed(
        test_db_session,
        [
            "ok",
            "empty_text",
            "blank",
            "ok",
            "degenerate",
            None,
            "text_layer",
            "recovered",
            "empty_text",
        ],
    )

    summary = DocumentRepository(test_db_session).page_quality_summary("DOC_PQ")

    assert summary == {
        "counts": {
            "ok": 2,
            "empty_text": 2,
            "blank": 1,
            "degenerate": 1,
            "text_layer": 1,
            "recovered": 1,
            "unknown": 1,
        },
        "reocr_pages": [2, 5, 9],
    }


def test_summary_of_a_document_without_pages_is_empty(test_db_session):
    test_db_session.add(Document(id="DOC_EMPTY", title="e", total_pages=0))
    test_db_session.flush()

    summary = DocumentRepository(test_db_session).page_quality_summary("DOC_EMPTY")

    assert summary == {"counts": {}, "reocr_pages": []}
