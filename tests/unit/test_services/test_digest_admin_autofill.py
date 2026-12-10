"""The digest's "Thông tin quản trị CSDL" fills itself in on approval.

Owner's rule: the block is filled only once someone allowed to approve has
approved the document; before that the digest is an ordinary draft. The values
are derived when the digest is assembled — never stored — so withdrawing the
approval empties them again, and a value an editor typed by hand still wins.
"""

from datetime import datetime

import pytest

from data.db_models import Document, IntegrationClient, User
from services import document_review_service as review
from services.digest_service import DigestService
from utils.digest_admin import with_approval_values


@pytest.fixture
def people(test_db_session):
    if test_db_session.get(User, "USR_AF_OWN") is None:
        test_db_session.add_all(
            [
                User(
                    id="USR_AF_OWN",
                    username="thao",
                    password_hash="x",
                    full_name="Nguyễn Mạnh Thao",
                    group="LIBRARY",
                    role="MEMBER",
                ),
                User(
                    id="USR_AF_REV",
                    username="hieudinh",
                    password_hash="x",
                    full_name="Trần Văn Duyệt",
                    group="LIBRARY",
                    role="REVIEWER",
                ),
                User(
                    id="USR_AF_NONAME",
                    username="reviewer2",
                    password_hash="x",
                    full_name="  ",
                    group="LIBRARY",
                    role="REVIEWER",
                ),
                User(
                    id="USR_AF_SVC",
                    username="svc_abc",
                    password_hash="x",
                    full_name="Tích hợp: Thư viện",
                    group="LIBRARY",
                    role="MEMBER",
                ),
            ]
        )
        test_db_session.add(
            IntegrationClient(
                id="CLI_AF",
                name="Thư viện",
                api_key_prefix="p",
                api_key_hash="af-hash",
                webhook_secret="s",
                service_user_id="USR_AF_SVC",
            )
        )
        test_db_session.commit()
    return test_db_session


def _doc(db, doc_id, owner):
    doc = Document(id=doc_id, user_id=owner, title="T", processing_status="EXTRACTED")
    db.add(doc)
    db.commit()
    return doc


def test_a_draft_has_no_approval_values(people):
    doc = _doc(people, "DOC_AF_1", "USR_AF_OWN")
    assert review.approval_admin_values(people, doc) == {}


def test_approval_fills_summarizer_reviewer_and_entry_date(people):
    doc = _doc(people, "DOC_AF_2", "USR_AF_OWN")
    review.set_approved(people, doc, people.get(User, "USR_AF_REV"), approved=True)
    # 20:30 UTC on 9 Dec is already 10 Dec in Vietnam (UTC+7).
    doc.reviewed_at = datetime(2026, 12, 9, 20, 30)

    assert review.approval_admin_values(people, doc) == {
        "reviewer": "Nguyễn Mạnh Thao",
        "reviewer_approved": "Trần Văn Duyệt",
        "entry_date": "10/12/2026",
    }


def test_username_stands_in_for_a_blank_full_name(people):
    doc = _doc(people, "DOC_AF_3", "USR_AF_OWN")
    review.set_approved(people, doc, people.get(User, "USR_AF_NONAME"), approved=True)
    assert review.approval_admin_values(people, doc)["reviewer_approved"] == "reviewer2"


def test_integration_document_leaves_the_summarizer_empty(people):
    doc = _doc(people, "DOC_AF_4", "USR_AF_SVC")
    review.set_approved(people, doc, people.get(User, "USR_AF_REV"), approved=True)
    values = review.approval_admin_values(people, doc)
    assert values["reviewer"] == ""
    assert values["reviewer_approved"] == "Trần Văn Duyệt"


def test_unapprove_returns_the_block_to_draft(people):
    doc = _doc(people, "DOC_AF_5", "USR_AF_OWN")
    reviewer = people.get(User, "USR_AF_REV")
    review.set_approved(people, doc, reviewer, approved=True)
    review.set_approved(people, doc, reviewer, approved=False)
    assert review.approval_admin_values(people, doc) == {}


class TestManualValuesWin:
    def test_typed_value_overrides_the_derived_one(self):
        merged = with_approval_values(
            {"reviewer": "Người khác", "reviewer_approved": "", "entry_date": "", "group": "N1"},
            {"reviewer": "Thao", "reviewer_approved": "Duyệt", "entry_date": "10/12/2026"},
        )
        assert merged["reviewer"] == "Người khác"
        assert merged["reviewer_approved"] == "Duyệt"
        assert merged["entry_date"] == "10/12/2026"
        assert merged["group"] == "N1"

    def test_no_approval_keeps_the_manual_block(self):
        manual = {"reviewer": "A", "reviewer_approved": "", "entry_date": ""}
        assert with_approval_values(manual, {})["reviewer_approved"] == ""
        assert with_approval_values(manual, {})["reviewer"] == "A"


def test_assembled_digest_carries_the_approval(people):
    doc = _doc(people, "DOC_AF_6", "USR_AF_OWN")
    review.set_approved(people, doc, people.get(User, "USR_AF_REV"), approved=True)

    digest = DigestService().assemble(people, "DOC_AF_6")

    assert digest.reviewer == "Nguyễn Mạnh Thao"
    assert digest.reviewer_approved == "Trần Văn Duyệt"
    assert digest.entry_date
