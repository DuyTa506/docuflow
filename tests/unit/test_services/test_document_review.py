"""One human sign-off per document, and a record of what reached the library.

AI output (OCR, translation, digest) is a draft until a person approves the
document; only an approved document is pushed to the library, and once pushed
the document keeps the library's own record id so a later push updates that
record instead of creating a second one.
"""

import uuid
from types import SimpleNamespace

import pytest

from data.db_models import Document
from services import document_review_service as review


@pytest.fixture
def doc(test_db_session):
    d = Document(id=f"DOC_{uuid.uuid4().hex[:8]}", title="T", processing_status="EXTRACTED")
    test_db_session.add(d)
    test_db_session.commit()
    return d


REVIEWER = SimpleNamespace(id="USR_009")


def test_a_new_document_is_pending_and_not_synced(doc):
    view = review.status_view(doc)
    assert view["review_status"] == "PENDING"
    assert view["sync_status"] == "NOT_SYNCED"
    assert view["library_record_id"] is None


def test_approve_records_who_and_when(test_db_session, doc):
    view = review.set_approved(test_db_session, doc, REVIEWER, approved=True)

    assert view["review_status"] == "APPROVED"
    assert view["reviewed_by"] == "USR_009"
    assert view["reviewed_at"]


def test_unapprove_returns_to_pending(test_db_session, doc):
    review.set_approved(test_db_session, doc, REVIEWER, approved=True)
    view = review.set_approved(test_db_session, doc, REVIEWER, approved=False)

    assert view["review_status"] == "PENDING"
    assert view["reviewed_by"] is None and view["reviewed_at"] is None


def test_a_document_without_ocr_cannot_be_approved(test_db_session, doc):
    doc.processing_status = "EXTRACT_IN_PROGRESS"
    with pytest.raises(review.ReviewRefused, match="OCR"):
        review.set_approved(test_db_session, doc, REVIEWER, approved=True)
    assert doc.review_status == "PENDING"


def test_mark_synced_keeps_the_library_record_id(test_db_session, doc):
    view = review.mark_synced(test_db_session, doc, "LIB-42")
    assert view["sync_status"] == "SYNCED"
    assert view["library_record_id"] == "LIB-42"
    assert view["synced_at"]


def test_a_resync_without_an_id_keeps_the_known_one(test_db_session, doc):
    review.mark_synced(test_db_session, doc, "LIB-42")
    view = review.mark_synced(test_db_session, doc, None)
    assert view["library_record_id"] == "LIB-42"
