"""Extraction stamps each stored page with its OCR quality flag (pages.ocr_quality)."""

import base64
import io
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from PIL import Image, ImageDraw

from services.extractors.ocr_extractor import DegenerateOcrError


def _session_cm(mock_session):
    cm = MagicMock()
    cm.__enter__ = MagicMock(return_value=mock_session)
    cm.__exit__ = MagicMock(return_value=False)
    return cm


def _b64(inked: bool) -> str:
    img = Image.new("RGB", (800, 1100), "white")
    if inked:
        draw = ImageDraw.Draw(img)
        for i in range(20):
            draw.rectangle([60, 100 + i * 40, 740, 114 + i * 40], fill="black")
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


# page → (markdown, recovered, inked image)
_OCR = {
    1: ("Chương 1", False, True),
    2: ("Bảng 2", True, True),
    3: ("", False, False),
    4: ("", False, True),
}


class _FakeOcrExtractor:
    def __init__(self, client, file_path):
        self.page_result = None
        self.recovered = False

    async def extract_page(self, page_number, **_kwargs):
        if page_number == 5:
            raise DegenerateOcrError("Degenerate OCR output detected (repetition loop)")
        markdown, recovered, inked = _OCR[page_number]
        result = MagicMock()
        result.page_num = page_number
        result.markdown = markdown
        result.layout_elements = []
        result.image_base64 = _b64(inked)
        self.page_result = result
        self.recovered = recovered
        return []


async def _fake_text_pages(self, *, pages, save_page, on_page_done, **_kwargs):
    for page_num in pages:
        markdown = "Abstract" if page_num == 6 else ""
        save_page(
            page_num,
            markdown_content=markdown,
            layout_dicts=[],
            image_width=800,
            image_height=1100,
            page_image_b64=_b64(page_num == 8),
        )
        on_page_done()


@pytest.mark.asyncio
async def test_every_pdf_page_gets_its_quality_flag():
    from services.document_service import DocumentService

    mock_session = MagicMock()
    mock_doc = MagicMock(source_language="en", quality_report=None)

    def query_side_effect(*args):
        q = MagicMock()
        q.filter.return_value.first.return_value = mock_doc
        q.filter.return_value.all.return_value = []
        q.filter.return_value.order_by.return_value.all.return_value = []
        q.filter.return_value.order_by.return_value.first.return_value = None
        return q

    mock_session.query.side_effect = query_side_effect
    mock_db_manager = MagicMock()
    mock_db_manager.session.side_effect = lambda: _session_cm(mock_session)
    page_types = {p: "scanned" for p in range(1, 6)} | {6: "text", 7: "text", 8: "text"}

    with (
        patch("services.extractors.docling_pdf_extractor.DoclingPdfExtractor") as MockPdf,
        patch(
            "services.extractors.docling_pdf_extractor.classify_pages",
            return_value=page_types,
        ),
        patch("services.extractors.docling_layout_extractor.DoclingLayoutExtractor"),
        patch.object(DocumentService, "_extract_text_pages", _fake_text_pages),
        patch("services.extractors.ocr_extractor.OcrExtractor", _FakeOcrExtractor),
        patch("services.storage_service.DocumentStorageService"),
        patch("openai.AsyncOpenAI"),
        patch("services.document_service.DigitizedText", MagicMock()),
        patch("services.task_manager.task_manager.submit", return_value="TASK_X"),
        patch("services.stage_dispatch.submit_stage", new_callable=AsyncMock),
        patch(
            "services.export_service.export_service.cache_ocr_exports_after_extract",
            new_callable=AsyncMock,
        ),
        patch("data.repositories.DocumentRepository") as MockRepo,
    ):
        MockPdf.return_value._doc = MagicMock()
        MockRepo.return_value.count_elements.return_value = 0
        await DocumentService()._run_extraction_body(
            "DOC_Q",
            file_path="/tmp/fake.pdf",
            fmt="pdf",
            total_pages=8,
            task_id=None,
            db_manager=mock_db_manager,
        )

    flags = {
        c.args[1]: c.args[2] for c in MockRepo.return_value.set_page_ocr_quality.call_args_list
    }
    assert {c.args[0] for c in MockRepo.return_value.set_page_ocr_quality.call_args_list} == {
        "DOC_Q"
    }
    assert flags == {
        1: "ok",
        2: "recovered",
        3: "blank",
        4: "empty_text",
        5: "degenerate",
        6: "text_layer",
        7: "blank",
        8: "empty_text",
    }
