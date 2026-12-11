"""The OCR quality flag is exposed read-only: a per-document summary on the detail
response and the flag on each row of GET .../pages (both additive fields)."""

from unittest.mock import MagicMock, patch

_SUMMARY = {"counts": {"ok": 3, "blank": 1, "empty_text": 1}, "reocr_pages": [4]}


def test_detail_carries_the_page_quality_summary(client):
    with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
        MockRepo.return_value.page_quality_summary.return_value = _SUMMARY
        resp = client.get("/api/v2/documents/DOC_001")

    assert resp.status_code == 200
    body = resp.json()
    assert body["ocr_quality"] == _SUMMARY
    assert body["id"] == "DOC_001"
    MockRepo.return_value.page_quality_summary.assert_called_once_with("DOC_001")


def test_pages_rows_carry_their_flag(client):
    page = MagicMock(
        id="PG_1",
        page_number=4,
        markdown_content="",
        image_width=800,
        image_height=1100,
        ocr_quality="empty_text",
    )
    with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
        MockRepo.return_value.get_pages.return_value = [page]
        resp = client.get("/api/v2/documents/DOC_001/pages")

    assert resp.status_code == 200
    assert resp.json()[0]["ocr_quality"] == "empty_text"
    assert resp.json()[0]["page_number"] == 4
