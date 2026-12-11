"""ExportService warm helpers: the exports a background warm pass keeps built.

Their keys must be exactly the ones an "auto" download reads, or a warm pass builds
objects no download ever serves and the first downloader still waits.
"""

from unittest.mock import MagicMock

from core.pdf_render.geometry import RENDERER_VERSION
from data.database import session_scope
from data.db_models import DigitizedText, Document, LayoutElement, Page, Translation
from services.export_service import ExportService

V = RENDERER_VERSION


def _svc(exists=lambda key: True):
    svc = ExportService.__new__(ExportService)  # skip __init__ (real MinIO client)
    svc.storage = MagicMock()
    svc.storage.exists.side_effect = exists
    return svc


def _seed(db, doc_id, *, overridden=False, spatial=True):
    db.add(
        Document(
            id=doc_id, title="Book", format="pdf", total_pages=1, processing_status="EXTRACTED"
        )
    )
    db.add(Page(id=f"{doc_id}_P1", document_id=doc_id, page_number=1, markdown_content="x"))
    if spatial:
        db.add(
            LayoutElement(
                id=f"{doc_id}_E1",
                page_id=f"{doc_id}_P1",
                label="text",
                text_content="x",
                bbox_x1=0,
                bbox_y1=0,
                bbox_x2=10,
                bbox_y2=10,
            )
        )
    db.add(
        DigitizedText(
            id=f"{doc_id}_DT", document_id=doc_id, ocr_content="x", text_overridden=overridden
        )
    )
    db.add(
        Translation(
            id=f"{doc_id}_TR",
            document_id=doc_id,
            target_language="vi",
            status="COMPLETED",
            translation_mode="block_based",
        )
    )
    db.add(
        Translation(id=f"{doc_id}_TF", document_id=doc_id, target_language="en", status="FAILED")
    )
    db.flush()
    return db.get(Document, doc_id)


def test_targets_cover_the_prebuild_set_under_current_version_keys():
    with session_scope() as db:
        doc = _seed(db, "DOC_W1")
        targets = {t.kind: t for t in _svc().warm_targets(db, doc)}

    d = "documents/DOC_W1"
    assert sorted(targets) == [
        "normalized_docx",
        "ocr_docx",
        "ocr_pdf",
        "translation_docx",
        "translation_pdf",
    ]
    assert targets["ocr_docx"].key == f"{d}/exports/ocr_spatial.docx"
    assert targets["normalized_docx"].key == f"{d}/exports/normalized_spatial.docx"
    assert targets["ocr_pdf"].key == f"{d}/exports/ocr_layout_facsimile_{V}.pdf"
    assert targets["ocr_pdf"].alt_keys == (f"{d}/exports/ocr_layout_reflow_{V}.pdf",)
    assert targets["translation_docx"].key == f"{d}/translations/DOC_W1_TR.docx"
    assert targets["translation_pdf"].key == f"{d}/translations/DOC_W1_TR.{V}.layout.pdf"
    assert targets["translation_pdf"].alt_keys == (f"{d}/translations/DOC_W1_TR.{V}.reflow.pdf",)


def test_an_uploaded_text_correction_adds_the_normalized_pdf():
    with session_scope() as db:
        doc = _seed(db, "DOC_W2", overridden=True)
        kinds = {t.kind for t in _svc().warm_targets(db, doc)}
    assert "normalized_pdf" in kinds


def test_native_word_documents_have_no_ocr_targets():
    with session_scope() as db:
        doc = _seed(db, "DOC_W3")
        doc.format = "docx"
        kinds = {t.kind for t in _svc().warm_targets(db, doc)}
    assert kinds == {"translation_docx", "translation_pdf"}


def test_target_keys_are_the_keys_an_auto_download_serves():
    """On a cache hit get_or_build_* returns the key it looked up: the target's key."""
    with session_scope() as db:
        doc = _seed(db, "DOC_W4")
        svc = _svc()
        for target in svc.warm_targets(db, doc):
            key, _media, data = svc.build_warm_target(db, doc, target)
            assert (key, data) == (target.key, None), target.kind


def test_a_non_spatial_document_warms_the_reflow_pdf():
    with session_scope() as db:
        doc = _seed(db, "DOC_W5", spatial=False)
        targets = {t.kind: t for t in _svc().warm_targets(db, doc)}
    assert targets["ocr_pdf"].key == f"documents/DOC_W5/exports/ocr_markdown_reflow_{V}.pdf"
    assert targets["ocr_pdf"].alt_keys == ()


def test_put_export_if_absent_keeps_an_export_stored_meanwhile():
    svc = _svc(exists=lambda key: True)
    assert svc.put_export_if_absent("k", b"new", content_type="application/pdf") is False
    svc.storage.put_bytes.assert_not_called()


def test_put_export_if_absent_stores_a_missing_export():
    svc = _svc(exists=lambda key: False)
    svc.storage.list_keys.return_value = []
    assert svc.put_export_if_absent("k", b"new", content_type="application/pdf") is True
    svc.storage.put_bytes.assert_called_once_with("k", b"new", content_type="application/pdf")
