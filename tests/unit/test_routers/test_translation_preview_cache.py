"""Translation page previews parse the stored row once per version.

GET .../translations/{tid}?preview_pages=N&page_from=M used to load and decode
the whole row (MBs of ``translated_content`` + ``translated_elements``) on every
call; the parsed split is now cached per (translation id, updated_at).
"""

import json
from datetime import datetime
from unittest.mock import patch

import pytest

from utils.preview_cache import preview_cache
from utils.preview_text import page_range, preview_flat_text, preview_translated_elements
from utils.translation_elements import deserialize_translated_elements

V1 = datetime(2026, 12, 11, 9, 0, 0)
V2 = datetime(2026, 12, 11, 9, 5, 0)
SEP = "\n\n---\n\n"


@pytest.fixture(autouse=True)
def _empty_cache():
    preview_cache.clear()
    yield
    preview_cache.clear()


class _Row:
    """A translation row that counts reads of its blob columns."""

    def __init__(self, *, mode, content, elements=None, updated_at=V1):
        self.id = "TRANS_001"
        self.document_id = "DOC_001"
        self.target_language = "vi"
        self.translation_mode = mode
        self.status = "COMPLETED"
        self.created_at = V1
        self.updated_at = updated_at
        self._content = content
        self._elements = elements
        self.reads = 0

    @property
    def translated_content(self):
        self.reads += 1
        return self._content

    @property
    def translated_elements(self):
        self.reads += 1
        return self._elements


def _element_row(**kw):
    elements = [
        {"page_number": p, "text_content": f"Trang {p} đoạn {i}", "bbox": {"x1": i}}
        for p in (1, 2, 3, 4, 5, 6)
        for i in (1, 2)
    ]
    elements.append({"page_number": 2, "text_content": "   "})
    return _Row(
        mode="block_based",
        content=SEP.join(f"Trang {p}" for p in range(1, 7)),
        elements=json.dumps(elements, ensure_ascii=False),
        **kw,
    )


def _flat_row(**kw):
    return _Row(mode="flat", content=SEP.join(f"  Trang {p}  " for p in range(1, 9)), **kw)


def _get(client, row, query, *, doc_pages=8):
    with (
        patch("serving.routers.translation_router.TranslationRepository") as MockRepo,
        patch("serving.routers.translation_router.DocumentRepository") as MockDocRepo,
    ):
        MockRepo.return_value.get.return_value = row
        MockDocRepo.return_value.count_pages.return_value = doc_pages
        MockDocRepo.return_value.get_pages.return_value = []
        resp = client.get(f"/api/v2/documents/DOC_001/translations/TRANS_001?{query}")
        assert resp.status_code == 200
        return resp, MockRepo.return_value.get


def _reference(row, preview_pages, page_from, doc_pages):
    """The pre-cache handler body, verbatim, as the oracle."""
    content = row._content
    truncated = False
    total_page_count = doc_pages or None
    if preview_pages and content:
        if row.translation_mode in ("element_based", "block_based") and row._elements:
            elements = deserialize_translated_elements(row._elements)
            if elements:
                total_page_count = max((e.get("page_number") or 1) for e in elements)
                content, truncated = preview_translated_elements(
                    elements, preview_pages, page_from=page_from
                )
        else:
            content, truncated = preview_flat_text(content, preview_pages, page_from=page_from)
    first_page, last_page = page_range(page_from, preview_pages, total_page_count)
    if preview_pages and content and last_page is None and total_page_count:
        content, truncated = "", True
    return {
        "translated_content": content,
        "truncated": truncated,
        "total_pages": total_page_count,
        "page_from": first_page,
        "page_to": last_page,
    }


_WINDOWS = [(n, f) for n in (1, 2, 5) for f in (1, 2, 3, 6, 7, 9)]


class TestCacheHitAndMiss:
    def test_paging_through_an_element_translation_reads_the_row_once(self, client):
        row = _element_row()
        for page in (1, 2, 3, 2, 3):
            _get(client, row, f"preview_pages=1&page_from={page}")
        assert row.reads == 2  # translated_content + translated_elements, once

    def test_paging_through_a_flat_translation_reads_the_row_once(self, client):
        row = _flat_row()
        for page in (1, 2, 3):
            _get(client, row, f"preview_pages=1&page_from={page}")
        assert row.reads == 1

    def test_preview_asks_the_repository_for_a_row_without_blobs(self, client):
        _, get = _get(client, _flat_row(), "preview_pages=1&page_from=2")
        get.assert_called_once_with("TRANS_001", "DOC_001", load_blobs=False)

    def test_full_read_still_loads_the_whole_row(self, client):
        _, get = _get(client, _flat_row(), "")
        get.assert_called_once_with("TRANS_001", "DOC_001")

    def test_a_row_without_updated_at_is_never_cached(self, client):
        row = _flat_row(updated_at=None)
        for page in (1, 2):
            _get(client, row, f"preview_pages=1&page_from={page}")
        assert row.reads == 2
        assert len(preview_cache) == 0


class TestInvalidation:
    def test_new_updated_at_serves_the_new_content(self, client):
        old = _flat_row()
        resp, _ = _get(client, old, "preview_pages=1&page_from=2")
        assert resp.json()["translated_content"] == "Trang 2"

        new = _Row(mode="flat", content=SEP.join(f"Mới {p}" for p in range(1, 9)), updated_at=V2)
        resp, _ = _get(client, new, "preview_pages=1&page_from=2")
        assert resp.json()["translated_content"] == "Mới 2"
        assert new.reads == 1

    def test_same_updated_at_keeps_serving_the_cached_split(self, client):
        _get(client, _flat_row(), "preview_pages=1&page_from=1")
        same_version = _Row(mode="flat", content="would differ", updated_at=V1)
        resp, _ = _get(client, same_version, "preview_pages=1&page_from=2")
        assert resp.json()["translated_content"] == "Trang 2"
        assert same_version.reads == 0


class TestOutputUnchanged:
    @pytest.mark.parametrize("make_row", [_element_row, _flat_row], ids=["elements", "flat"])
    def test_every_window_matches_the_pre_cache_handler(self, client, make_row):
        for n, f in _WINDOWS:
            for row in (make_row(), make_row(updated_at=None)):  # cached, then bypass
                resp, _ = _get(client, row, f"preview_pages={n}&page_from={f}")
                data = resp.json()
                expected = _reference(row, n, f, 8)
                assert {k: data[k] for k in expected} == expected, (n, f)

    @pytest.mark.parametrize("make_row", [_element_row, _flat_row], ids=["elements", "flat"])
    def test_cold_and_warm_responses_are_byte_identical(self, client, make_row):
        for n, f in _WINDOWS:
            preview_cache.clear()
            cold, _ = _get(client, make_row(), f"preview_pages={n}&page_from={f}")
            warm, _ = _get(client, make_row(), f"preview_pages={n}&page_from={f}")
            assert cold.content == warm.content, (n, f)

    def test_element_mode_with_unparseable_elements_returns_content_whole(self, client):
        row = _Row(mode="element_based", content="whole\n---\ntext", elements="not json")
        resp, _ = _get(client, row, "preview_pages=1&page_from=2")
        assert resp.json()["translated_content"] == "whole\n---\ntext"
        assert resp.json()["truncated"] is False

    def test_empty_translation_stays_empty(self, client):
        resp, _ = _get(client, _Row(mode="flat", content=None), "preview_pages=1&page_from=2")
        assert resp.json()["translated_content"] is None
