"""The library-sync page lists approved documents, optionally only the synced ones.

GET /documents and GET /search take ``review_status`` and ``sync_status`` filters,
so the sync page reuses the existing search criteria instead of a new endpoint.
Search also matches the book's own title (``title_display``), which is what the
list shows, not only the filename stem in ``Document.title``.
"""

import pytest

from data.db_models import Document
from data.repositories.document_repo import DocumentRepository
from services.search_service import SearchService

DOCS = [
    # id, owner, review, sync, filename stem, book title
    ("DOC_A", "USR_1", "APPROVED", "SYNCED", "slyu036a", "Engineer's Guide to Power Topologies"),
    ("DOC_B", "USR_1", "APPROVED", "NOT_SYNCED", "0471208140", "Introduction to Power Converters"),
    ("DOC_C", "USR_1", "PENDING", "NOT_SYNCED", "power_draft", "Power Draft"),
    ("DOC_D", "USR_2", "APPROVED", "SYNCED", "other_owner", "Power Systems"),
]


@pytest.fixture
def db(test_db_session):
    for doc_id, owner, review, sync, stem, book in DOCS:
        test_db_session.add(
            Document(
                id=doc_id,
                user_id=owner,
                title=stem,
                original_filename=f"{stem}.pdf",
                total_pages=1,
                processing_status="EXTRACTED",
                review_status=review,
                sync_status=sync,
                bibliographic_metadata={"title_display": book},
            )
        )
    test_db_session.flush()
    return test_db_session


OURS = {d[0] for d in DOCS}


def _ids(docs):
    """Only this file's rows: the shared test database holds other tests' documents."""
    return sorted(d.id for d in docs if d.id in OURS)


class TestDocumentList:
    def test_approved_only(self, db):
        repo = DocumentRepository(db)

        assert _ids(repo.list(limit=1000, review_status="APPROVED")) == ["DOC_A", "DOC_B", "DOC_D"]

    def test_approved_and_synced(self, db):
        repo = DocumentRepository(db)

        docs = repo.list(limit=1000, review_status="APPROVED", sync_status="SYNCED")

        assert _ids(docs) == ["DOC_A", "DOC_D"]
        assert repo.count(review_status="APPROVED", sync_status="SYNCED") == len(
            repo.list(limit=1000, review_status="APPROVED", sync_status="SYNCED")
        )

    def test_a_member_still_sees_only_their_own(self, db):
        repo = DocumentRepository(db)

        docs = repo.list_for_user("USR_1", review_status="APPROVED", sync_status="SYNCED")

        assert _ids(docs) == ["DOC_A"]
        assert repo.count_for_user("USR_1", review_status="APPROVED") == 2

    def test_no_filter_is_unchanged(self, db):
        assert _ids(DocumentRepository(db).list(limit=1000)) == sorted(OURS)


class TestSearch:
    def _search(self, db, q, **kw):
        result = SearchService().search(db, query=q, search_in=["title"], is_admin=True, **kw)
        ids = sorted(i["id"] for i in result["items"] if i["id"] in OURS)
        return ids, len(ids)

    def test_filters_apply_to_search(self, db):
        assert self._search(db, "power", review_status="APPROVED") == (
            ["DOC_A", "DOC_B", "DOC_D"],
            3,
        )
        assert self._search(db, "power", review_status="APPROVED", sync_status="SYNCED") == (
            ["DOC_A", "DOC_D"],
            2,
        )

    def test_title_search_matches_the_book_title_not_only_the_filename(self, db):
        """DOC_A's filename stem is "slyu036a"; the list shows the book title."""
        assert self._search(db, "Engineer") == (["DOC_A"], 1)

    def test_a_member_still_sees_only_their_own(self, db):
        result = SearchService().search(
            db, query="power", search_in=["title"], user_id="USR_1", sync_status="SYNCED"
        )
        assert [i["id"] for i in result["items"] if i["id"] in OURS] == ["DOC_A"]


def test_search_results_carry_the_real_statuses(db):
    """Search items used to omit them, so the schema filled in PENDING / NOT_SYNCED."""
    result = SearchService().search(db, query="Engineer", search_in=["title"], is_admin=True)
    item = next(i for i in result["items"] if i["id"] == "DOC_A")

    assert (item["review_status"], item["sync_status"]) == ("APPROVED", "SYNCED")
