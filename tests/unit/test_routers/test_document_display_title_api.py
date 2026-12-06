"""GET /documents and GET /documents/{id} return the digest's title as display_title."""

BOOK = "Engineer's Guide to Power Topologies (Hướng dẫn kỹ sư về các cấu trúc mạch công suất)"


def test_list_and_detail_carry_it(client):
    from unittest.mock import MagicMock, patch

    from tests.unit.test_routers.test_documents_router import _doc

    doc = _doc()
    doc.bibliographic_metadata = {"title_display": BOOK}
    with patch("serving.routers.documents_router.DocumentRepository") as Repo:
        Repo.return_value = repo = MagicMock()
        repo.list_for_user.return_value = [doc]
        repo.count_for_user.return_value = 1
        listed = client.get("/api/v2/documents").json()["items"][0]
    with patch(
        "serving.routers.documents_router.get_authorized_document", return_value=doc
    ):
        detail = client.get("/api/v2/documents/DOC_001").json()

    assert listed["display_title"] == BOOK, listed
    assert detail["display_title"] == BOOK, detail
    assert listed["title"] == "Test Doc"  # unchanged for existing callers


def test_search_carries_it():
    from unittest.mock import MagicMock

    from services.search_service import SearchService
    from tests.unit.test_routers.test_documents_router import _doc

    doc = _doc()
    doc.bibliographic_metadata = {"title_display": BOOK}
    db = MagicMock()
    db.query.return_value.filter.return_value.all.return_value = [doc]
    db.query.return_value.filter.return_value.order_by.return_value.all.return_value = []

    items = SearchService._build_list_items(db, [("DOC_001", None, "title")])

    assert items[0]["display_title"] == BOOK
