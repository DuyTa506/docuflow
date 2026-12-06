"""A translation PDF keeps its layout when a few pages fail the render check.

The export built when a translation finishes asks for ``layout``; a download
after the cache was rebuilt asked for ``auto``, and one flagged page (92
unprintable bytes in a 195-page book) turned the whole book into a text-only
PDF. The same translation must download the same way however it is reached.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from core.pdf_render.quality import QualityIssue, aggregate_quality
from services.export_service import ExportService


def _svc():
    svc = ExportService.__new__(ExportService)
    svc.storage = MagicMock()
    svc.storage.exists.return_value = False
    svc._resolve_original_pdf = MagicMock(return_value=(None, False))
    svc._put_quality_manifest = MagicMock()
    svc._build_reflow_pdf = MagicMock(return_value=b"reflow")
    return svc


def _export(svc, pdf_mode="auto"):
    flagged = aggregate_quality(
        [QualityIssue(76, "missing_glyph", "region p76_2 missing 92 glyphs", critical=True)],
        pages_checked=195,
        pdf_mode="layout",
    )
    doc = MagicMock(id="DOC_1", title="Book", file_path=None)
    trans = MagicMock(
        id="T1",
        target_language="vi",
        translation_mode="block_based",
        translated_elements="[...]",
        translated_content="flat",
    )
    with (
        patch(
            "services.export_service.deserialize_translated_elements",
            return_value=[{"page_number": 1}],
        ),
        patch("services.export_service.DocumentRepository"),
        patch("utils.export_paths.translation_spatial_plan", return_value=(True, True)),
        patch(
            "services.export_service.build_pdf_bytes_from_elements",
            return_value=(b"layout", SimpleNamespace(pdf_mode="layout", quality=flagged)),
        ),
        patch("services.export_service._resolve_export_page_backgrounds", return_value={}),
    ):
        return svc.get_or_build_translation_export(
            MagicMock(), doc, trans, source="auto", fmt="pdf", pdf_mode=pdf_mode
        )


def test_a_flagged_page_does_not_turn_the_book_into_reflow():
    svc = _svc()
    key, name, _media, data = _export(svc)

    assert data == b"layout"
    assert name.endswith(".layout.pdf")
    assert key == svc.translation_export_key("DOC_1", "T1", "pdf", pdf_mode="layout")
    svc._build_reflow_pdf.assert_not_called()
    svc._put_quality_manifest.assert_called_once()  # the flagged page is still recorded


def test_auto_and_the_finished_translation_export_agree():
    assert _export(_svc(), "auto")[3] == _export(_svc(), "layout")[3]
