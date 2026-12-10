"""One page of the OCR / translation PDF for the result viewer.

The viewer shows the page as the downloaded file looks. A cached full export is
sliced (one page out of the book); without one, only that page is rendered with
the same renderer the download uses. Word sources and flat text have no page
view (409 in the router); a missing page or translation output is a 404.
"""

from unittest.mock import MagicMock

import fitz
import pytest

from services.export_service import ExportService, PageViewUnavailable, slice_pdf_page


def _pdf(pages: int) -> bytes:
    doc = fitz.open()
    for n in range(1, pages + 1):
        doc.new_page().insert_text((72, 72), f"page {n}")
    data = doc.tobytes()
    doc.close()
    return data


def _page_count_and_text(data: bytes) -> tuple[int, str]:
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        return doc.page_count, doc[0].get_text().strip()
    finally:
        doc.close()


def _svc(cached: dict | None = None):
    svc = ExportService.__new__(ExportService)  # skip __init__ (real MinIO client)
    svc.storage = MagicMock()
    cached = cached or {}
    svc.storage.exists.side_effect = lambda key: key in cached
    svc.storage.get_bytes.side_effect = lambda key: cached[key]
    return svc


def _pdf_doc(fmt="pdf"):
    return MagicMock(id="DOC_1", title="Book", format=fmt, file_path=None)


def _page(number=2, elements=None):
    page = MagicMock(page_number=number, image_width=600, image_height=800)
    page.layout_elements = elements if elements is not None else []
    return page


@pytest.fixture
def repo(monkeypatch):
    repo = MagicMock()
    repo.get_page.side_effect = lambda doc_id, n: _page(n) if 1 <= n <= 3 else None
    repo.get_digitized_text.return_value = MagicMock(text_overridden=False)
    monkeypatch.setattr("services.export_service.DocumentRepository", lambda db: repo)
    monkeypatch.setattr("utils.export_paths.spatial_export_plan", lambda *a, **kw: (True, False))
    monkeypatch.setattr("services.export_service._resolve_export_page_backgrounds", lambda *a: {})
    return repo


@pytest.fixture
def renderer(monkeypatch):
    calls = []

    def _build(elements, pages, **kwargs):
        calls.append({"elements": list(elements), "pages": list(pages), **kwargs})
        return _pdf(1), MagicMock()

    monkeypatch.setattr("services.export_service.build_pdf_bytes_from_elements", _build)
    return calls


class TestSlicePdfPage:
    def test_returns_that_page_alone(self):
        assert _page_count_and_text(slice_pdf_page(_pdf(3), 2)) == (1, "page 2")

    def test_past_the_end_is_none(self):
        assert slice_pdf_page(_pdf(3), 4) is None


class TestOcrPageView:
    def _facsimile_key(self):
        return ExportService.ocr_export_key(
            "DOC_1", content_type="ocr", mode="layout", fmt="pdf", pdf_mode="facsimile"
        )

    def test_slices_the_cached_facsimile_export(self, repo, renderer):
        svc = _svc({self._facsimile_key(): _pdf(3)})

        data = svc.ocr_page_pdf(MagicMock(), _pdf_doc(), 2)

        assert _page_count_and_text(data) == (1, "page 2")
        assert renderer == []

    def test_renders_only_that_page_without_a_cached_export(self, repo, renderer):
        own = MagicMock(sequence_order=1)
        repo.get_page.side_effect = lambda doc_id, n: _page(n, elements=[own])
        svc = _svc()

        data = svc.ocr_page_pdf(MagicMock(), _pdf_doc(), 2)

        assert _page_count_and_text(data)[0] == 1
        (call,) = renderer
        assert [p.page_number for p in call["pages"]] == [2]
        assert call["elements"] == [own]
        assert call["pdf_mode"] == "facsimile"
        assert call["text_kind"] == "ocr"

    def test_a_reflow_fallback_export_is_not_sliced(self, repo, renderer):
        """A reflow text PDF is not page-aligned: page 2 of it is not page 2 of the book."""
        reflow = ExportService.ocr_export_key(
            "DOC_1", content_type="ocr", mode="layout", fmt="pdf", pdf_mode="reflow"
        )
        svc = _svc({reflow: _pdf(3)})

        svc.ocr_page_pdf(MagicMock(), _pdf_doc(), 2)

        assert len(renderer) == 1

    def test_page_out_of_range_is_not_found(self, repo, renderer):
        with pytest.raises(FileNotFoundError):
            _svc().ocr_page_pdf(MagicMock(), _pdf_doc(), 9)

    def test_no_extracted_text_is_not_found(self, repo, renderer):
        repo.get_digitized_text.return_value = None
        with pytest.raises(FileNotFoundError):
            _svc().ocr_page_pdf(MagicMock(), _pdf_doc(), 2)

    def test_word_source_has_no_page_view(self, repo, renderer):
        with pytest.raises(PageViewUnavailable):
            _svc().ocr_page_pdf(MagicMock(), _pdf_doc(fmt="docx"), 1)

    def test_text_only_download_has_no_page_view(self, repo, renderer, monkeypatch):
        monkeypatch.setattr(
            "utils.export_paths.spatial_export_plan", lambda *a, **kw: (False, False)
        )
        with pytest.raises(PageViewUnavailable):
            _svc().ocr_page_pdf(MagicMock(), _pdf_doc(), 2)


def _translation(mode="block_based", status="COMPLETED", elements=None, file_path=None):
    import json

    t = MagicMock(id="TR_1", target_language="vi", translation_mode=mode, status=status)
    t.translated_file_path = file_path
    t.translated_elements = json.dumps(elements) if elements is not None else None
    return t


_ELEMENTS = [
    {"page_number": 1, "label": "text", "translated_text": "một"},
    {"page_number": 2, "label": "text", "translated_text": "hai"},
    {"page_number": 3, "label": "text", "translated_text": "ba"},
]


class TestTranslationPageView:
    def _layout_key(self):
        return ExportService.translation_export_key("DOC_1", "TR_1", "pdf", pdf_mode="layout")

    def test_slices_the_cached_layout_export(self, repo, renderer):
        svc = _svc({self._layout_key(): _pdf(3)})

        data = svc.translation_page_pdf(
            MagicMock(), _pdf_doc(), _translation(elements=_ELEMENTS), 3
        )

        assert _page_count_and_text(data) == (1, "page 3")
        assert renderer == []

    def test_renders_only_that_page_without_a_cached_export(self, repo, renderer):
        svc = _svc()

        data = svc.translation_page_pdf(
            MagicMock(), _pdf_doc(), _translation(elements=_ELEMENTS), 2
        )

        assert _page_count_and_text(data)[0] == 1
        (call,) = renderer
        assert [p.page_number for p in call["pages"]] == [2]
        assert [e["translated_text"] for e in call["elements"]] == ["hai"]
        assert call["pdf_mode"] == "layout"
        assert call["text_kind"] == "translation"
        assert call["lang"] == "vi"

    def test_slices_a_pdf_overlay_translation(self, repo, renderer):
        key = "documents/DOC_1/translations/TR_1.pdf"
        svc = _svc({key: _pdf(3)})

        data = svc.translation_page_pdf(
            MagicMock(), _pdf_doc(), _translation(mode="pdf_overlay", file_path=key), 1
        )

        assert _page_count_and_text(data) == (1, "page 1")

    def test_unfinished_translation_is_not_found(self, repo, renderer):
        with pytest.raises(FileNotFoundError):
            _svc().translation_page_pdf(
                MagicMock(), _pdf_doc(), _translation(status="IN_PROGRESS", elements=_ELEMENTS), 1
            )

    def test_page_out_of_range_is_not_found(self, repo, renderer):
        with pytest.raises(FileNotFoundError):
            _svc().translation_page_pdf(
                MagicMock(), _pdf_doc(), _translation(elements=_ELEMENTS), 9
            )

    @pytest.mark.parametrize("mode", ["docx_inplace", "flat", "tree"])
    def test_modes_without_a_page_layout_have_no_page_view(self, repo, renderer, mode):
        with pytest.raises(PageViewUnavailable):
            _svc().translation_page_pdf(MagicMock(), _pdf_doc(), _translation(mode=mode), 1)
