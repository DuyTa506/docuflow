"""Text page previews read the normalized text once per version.

GET .../text?preview_pages=N&page_from=M used to read the whole normalized text
(inline, or MBs from MinIO when offloaded) on every call; its page split is now
cached per (digitized-text id, its updated_at, its object key, document updated_at).
"""

from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from utils.preview_cache import preview_cache

V1 = datetime(2026, 12, 11, 9, 0, 0)
V2 = datetime(2026, 12, 11, 9, 5, 0)
SEP = "\n\n---\n\n"


@pytest.fixture(autouse=True)
def _empty_cache():
    preview_cache.clear()
    yield
    preview_cache.clear()


class _Dt:
    """A digitized-text row that counts reads of its normalized blob."""

    def __init__(self, normalized, *, updated_at=V1, key=None):
        self.id = "DT_001"
        self.document_id = "DOC_001"
        self.ocr_content = "unused"
        self.ocr_content_key = None
        self.normalized_content_key = key
        self.updated_at = updated_at
        self._normalized = normalized
        self.reads = 0

    @property
    def normalized_content(self):
        self.reads += 1
        return self._normalized


def _normalized(prefix="Norm"):
    return SEP.join(f"{prefix} {i}" for i in range(1, 9))


def _get(client, dt, query, *, doc_updated_at=V1, total=8):
    doc = MagicMock()
    doc.updated_at = doc_updated_at
    rows = [MagicMock(page_number=1, markdown_content="Page")]
    with (
        patch("serving.routers.documents_router.get_authorized_document", return_value=doc),
        patch("serving.routers.documents_router.DocumentRepository") as MockRepo,
    ):
        repo = MockRepo.return_value
        repo.get_digitized_text.return_value = dt
        repo.count_pages.return_value = total
        repo.get_pages.return_value = rows
        resp = client.get(f"/api/v2/documents/DOC_001/text?{query}")
        assert resp.status_code == 200
        return resp, repo


class TestCacheHitAndMiss:
    def test_paging_reads_the_normalized_text_once(self, client):
        dt = _Dt(_normalized())
        for page in (1, 2, 3, 2):
            resp, _ = _get(client, dt, f"preview_pages=1&page_from={page}")
        assert resp.json()["normalized_content"] == "Norm 2"
        assert dt.reads == 1

    def test_offloaded_text_is_fetched_once(self, client):
        dt = _Dt(None, key="documents/DOC_001/normalized.md")
        with patch("utils.content_storage.get_object_storage") as storage:
            storage.return_value.exists.return_value = True
            storage.return_value.get_bytes.return_value = _normalized().encode("utf-8")
            for page in (1, 2, 3):
                resp, _ = _get(client, dt, f"preview_pages=1&page_from={page}")
        assert resp.json()["normalized_content"] == "Norm 3"
        assert storage.return_value.get_bytes.call_count == 1

    def test_preview_asks_the_repository_for_a_row_without_blobs(self, client):
        _, repo = _get(client, _Dt(_normalized()), "preview_pages=1&page_from=2")
        repo.get_digitized_text.assert_called_once_with("DOC_001", load_blobs=False)

    def test_full_read_still_loads_the_whole_row(self, client):
        _, repo = _get(client, _Dt(_normalized()), "")
        repo.get_digitized_text.assert_called_once_with("DOC_001")

    def test_a_row_without_updated_at_is_never_cached(self, client):
        dt = _Dt(_normalized(), updated_at=None)
        for page in (1, 2):
            _get(client, dt, f"preview_pages=1&page_from={page}")
        assert dt.reads == 2


class TestInvalidation:
    def test_new_row_updated_at_serves_the_new_text(self, client):
        _get(client, _Dt(_normalized()), "preview_pages=1&page_from=2")
        resp, _ = _get(
            client, _Dt(_normalized("Sửa"), updated_at=V2), "preview_pages=1&page_from=2"
        )
        assert resp.json()["normalized_content"] == "Sửa 2"

    def test_new_document_updated_at_serves_the_new_text(self, client):
        """Re-OCR rewrites an offloaded object under the same key and leaves the
        digitized-text row unchanged; the document row's updated_at still moves."""
        _get(client, _Dt(_normalized()), "preview_pages=1&page_from=2")
        resp, _ = _get(
            client, _Dt(_normalized("Mới")), "preview_pages=1&page_from=2", doc_updated_at=V2
        )
        assert resp.json()["normalized_content"] == "Mới 2"


class TestOutputUnchanged:
    @pytest.mark.parametrize(
        "query",
        [
            "preview_pages=1&page_from=1",
            "preview_pages=2&page_from=3",
            "preview_pages=1&page_from=8",
            "preview_pages=1&page_from=9",
            "preview_pages=50&page_from=1",
            "",
        ],
    )
    def test_cached_and_uncached_responses_are_byte_identical(self, client, query):
        uncached, _ = _get(client, _Dt(_normalized(), updated_at=None), query)
        cold, _ = _get(client, _Dt(_normalized()), query)
        warm, _ = _get(client, _Dt(_normalized()), query)
        assert cold.content == uncached.content
        assert warm.content == uncached.content

    @pytest.mark.parametrize(
        "query", ["preview_pages=1&page_from=1", "preview_pages=1&page_from=2"]
    )
    def test_empty_normalized_still_falls_back_to_the_ocr_window(self, client, query):
        uncached, _ = _get(client, _Dt("", updated_at=None), query)
        cached, _ = _get(client, _Dt(""), query)
        assert cached.content == uncached.content
        assert uncached.json()["normalized_content"] == ("Page" if query.endswith("=1") else "")
