"""Who sees which documents once library staff split into summarisers and reviewers.

A REVIEWER ("Hiệu đính, phê duyệt") sees every document owned by a LIBRARY-group
account — library staff and the integration service account alike — and never a
teacher's. A MEMBER sees only their own; an ADMIN sees everything.
"""

import pytest

from data.db_models import Document, Task, User
from services import document_access as access
from services.search_service import SearchService

OWNERS = [
    # id, group, role
    ("USR_DA_LIB", "LIBRARY", "MEMBER"),
    ("USR_DA_SVC", "LIBRARY", "MEMBER"),  # integration service account
    ("USR_DA_TEA", "TEACHER", "MEMBER"),
    ("USR_DA_REV", "LIBRARY", "REVIEWER"),
]
DOCS = [("DOC_DA_LIB", "USR_DA_LIB"), ("DOC_DA_SVC", "USR_DA_SVC"), ("DOC_DA_TEA", "USR_DA_TEA")]
OURS = {d for d, _ in DOCS}


@pytest.fixture
def db(test_db_session):
    if test_db_session.get(User, "USR_DA_LIB") is None:
        for uid, group, role in OWNERS:
            test_db_session.add(
                User(
                    id=uid,
                    username=uid.lower(),
                    password_hash="x",
                    group=group,
                    role=role,
                    status="ACTIVE",
                )
            )
        for doc_id, owner in DOCS:
            test_db_session.add(
                Document(
                    id=doc_id,
                    user_id=owner,
                    title=f"accesscheck {doc_id}",
                    processing_status="EXTRACTED",
                )
            )
            test_db_session.add(
                Task(
                    id=f"TSK_{doc_id}", document_id=doc_id, task_type="EXTRACT", status="COMPLETED"
                )
            )
        test_db_session.commit()
    return test_db_session


def _visible(db, user):
    clause = access.visible_documents(user)
    q = db.query(Document.id)
    if clause is not None:
        q = q.filter(clause)
    return {row[0] for row in q.all()} & OURS


def test_reviewer_sees_library_and_integration_documents_not_teachers(db):
    reviewer = db.get(User, "USR_DA_REV")
    assert _visible(db, reviewer) == {"DOC_DA_LIB", "DOC_DA_SVC"}


def test_member_sees_only_own_documents(db):
    assert _visible(db, db.get(User, "USR_DA_TEA")) == {"DOC_DA_TEA"}
    assert _visible(db, db.get(User, "USR_DA_LIB")) == {"DOC_DA_LIB"}


def test_admin_has_no_filter(db):
    admin = User(id="USR_DA_ADM", username="x", password_hash="x", group="TEACHER", role="ADMIN")
    assert access.visible_documents(admin) is None


def test_can_see_follows_the_same_rule(db):
    reviewer = db.get(User, "USR_DA_REV")
    assert access.can_see(reviewer, db.get(Document, "DOC_DA_SVC"))
    assert not access.can_see(reviewer, db.get(Document, "DOC_DA_TEA"))
    member = db.get(User, "USR_DA_LIB")
    assert access.can_see(member, db.get(Document, "DOC_DA_LIB"))
    assert not access.can_see(member, db.get(Document, "DOC_DA_SVC"))


def test_document_without_owner_is_hidden_from_reviewer():
    reviewer = User(id="USR_X", group="LIBRARY", role="REVIEWER")
    assert not access.can_see(reviewer, Document(id="DOC_X", user_id=None, title="t"))


def test_only_reviewer_and_admin_may_approve():
    assert access.can_approve(User(role="REVIEWER"))
    assert access.can_approve(User(role="ADMIN"))
    assert not access.can_approve(User(role="MEMBER"))


@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/api/v2/documents/{document_id}/text/download"),
        ("POST", "/api/v2/documents/{document_id}/digest"),
        ("PATCH", "/api/v2/documents/{document_id}/digest"),
        ("PUT", "/api/v2/documents/{document_id}/digest/admin"),
        ("PUT", "/api/v2/documents/{document_id}/digest/termbase"),
        ("PUT", "/api/v2/documents/{document_id}/digest/kind"),
        ("PUT", "/api/v2/documents/{document_id}/review"),
        ("POST", "/api/v2/documents/{document_id}/library-sync"),
    ],
)
def test_reviewer_may_read_and_edit_the_digest(method, path):
    assert access.reviewer_may_call(method, path)


@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/api/v2/documents/upload"),
        ("POST", "/api/v2/documents/{document_id}/extract"),
        ("POST", "/api/v2/documents/{document_id}/text/upload"),
        ("POST", "/api/v2/documents/{document_id}/translations"),
        ("POST", "/api/v2/documents/{document_id}/translations/{translation_id}/upload"),
        ("POST", "/api/v2/documents/{document_id}/analysis"),
        ("POST", "/api/v2/documents/{document_id}/summaries/{summary_id}/upload"),
        ("DELETE", "/api/v2/documents/{document_id}"),
    ],
)
def test_reviewer_may_not_upload_run_or_edit_ocr_and_translation(method, path):
    assert not access.reviewer_may_call(method, path)


def test_reviewer_task_list_covers_library_documents(db):
    from api.dependencies import list_authorized_tasks

    tasks = list_authorized_tasks(db, db.get(User, "USR_DA_REV"))
    assert {t["document_id"] for t in tasks} & OURS == {"DOC_DA_LIB", "DOC_DA_SVC"}


def test_reviewer_search_never_returns_a_teacher_document(db):
    reviewer = db.get(User, "USR_DA_REV")
    result = SearchService().search(
        db,
        query="accesscheck",
        search_in=["title"],
        user_id=reviewer.id,
        scope=access.visible_documents(reviewer),
        limit=50,
    )
    assert {i["id"] for i in result["items"]} & OURS == {"DOC_DA_LIB", "DOC_DA_SVC"}


def test_member_search_scope_defaults_to_own_documents(db):
    result = SearchService().search(
        db, query="accesscheck", search_in=["title"], user_id="USR_DA_TEA", limit=50
    )
    assert {i["id"] for i in result["items"]} & OURS == {"DOC_DA_TEA"}


def test_reviewer_listing_through_the_repository(db):
    from data.repositories.document_repo import DocumentRepository

    clause = access.visible_documents(db.get(User, "USR_DA_REV"))
    repo = DocumentRepository(db)
    ids = {d.id for d in repo.list(limit=100, where=clause)} & OURS
    assert ids == {"DOC_DA_LIB", "DOC_DA_SVC"}
    assert repo.count(where=clause) >= 2
