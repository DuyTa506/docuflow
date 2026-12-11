from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException


@pytest.fixture(autouse=True)
def _authorized_document():
    mock_doc = MagicMock()
    mock_doc.id = "DOC_001"
    mock_doc.user_id = "USR_001"
    mock_doc.title = "Test Doc"
    mock_doc.original_filename = "test.docx"
    mock_doc.processing_status = "EXTRACTED"  # start endpoints require OCR done
    with patch(
        "serving.routers.translation_router.get_authorized_document",
        return_value=mock_doc,
    ):
        yield mock_doc


def _translation(tid="TRANS_001"):
    t = MagicMock()
    t.id = tid
    t.document_id = "DOC_001"
    t.target_language = "vi"
    t.translated_content = "Translated text"
    t.translated_file_path = None
    t.translated_elements = None
    t.translation_mode = "flat"
    t.status = "COMPLETED"
    t.created_at = None
    t.updated_at = None
    return t


def _doc():
    d = MagicMock()
    d.id = "DOC_001"
    d.title = "Test Doc"
    d.user_id = "USR_001"
    d.original_filename = "test.docx"
    return d


class TestStartTranslation:
    def test_success(self, client):
        with patch("serving.routers.translation_router._svc") as mock_svc:
            mock_svc.submit_async = AsyncMock(return_value=("TASK_001", "TRANS_001", False))
            resp = client.post(
                "/api/v2/documents/DOC_001/translations",
                json={
                    "target_language": "vi",
                    "domain": "general",
                },
            )
        assert resp.status_code == 200
        assert resp.json()["task_id"] == "TASK_001"
        assert resp.json()["resource_id"] == "TRANS_001"

    def test_document_not_found_returns_404(self, client):
        with patch("serving.routers.translation_router._svc") as mock_svc:
            mock_svc.submit_async = AsyncMock(side_effect=ValueError("Document not found"))
            resp = client.post("/api/v2/documents/DOC_999/translations")
        assert resp.status_code == 404


class TestListTranslations:
    def test_success(self, client):
        mock_t = _translation()
        with (
            patch("serving.routers.translation_router.DocumentRepository") as MockDocRepo,
            patch("serving.routers.translation_router.TranslationRepository") as MockTransRepo,
        ):
            MockDocRepo.return_value.get.return_value = MagicMock()
            MockTransRepo.return_value.list.return_value = [mock_t]
            resp = client.get("/api/v2/documents/DOC_001/translations")
        assert resp.status_code == 200
        assert len(resp.json()) == 1
        assert resp.json()[0]["target_language"] == "vi"

    def test_document_not_found_returns_404(self, client):
        with patch(
            "serving.routers.translation_router.get_authorized_document",
            side_effect=HTTPException(status_code=404, detail="Document not found"),
        ):
            resp = client.get("/api/v2/documents/DOC_999/translations")
        assert resp.status_code == 404


class TestGetTranslation:
    def test_success(self, client):
        mock_t = _translation()
        with (
            patch("serving.routers.translation_router.TranslationRepository") as MockRepo,
            patch("serving.routers.translation_router.DocumentRepository") as MockDocRepo,
        ):
            MockRepo.return_value.get.return_value = mock_t
            MockDocRepo.return_value.get_pages.return_value = []
            resp = client.get("/api/v2/documents/DOC_001/translations/TRANS_001")
        assert resp.status_code == 200
        assert resp.json()["id"] == "TRANS_001"
        assert resp.json()["status"] == "COMPLETED"

    def test_degraded_unit_count_is_exposed(self, client):
        """Units kept in the source language (wrong language / degenerate output)."""
        mock_t = _translation()
        mock_t.degraded_units = {"count": 3, "samples": [{"reason": "wrong_language"}]}
        with (
            patch("serving.routers.translation_router.TranslationRepository") as MockRepo,
            patch("serving.routers.translation_router.DocumentRepository") as MockDocRepo,
        ):
            MockRepo.return_value.get.return_value = mock_t
            MockDocRepo.return_value.get_pages.return_value = []
            resp = client.get("/api/v2/documents/DOC_001/translations/TRANS_001")
        assert resp.json()["degraded_units"] == 3

    def test_clean_translation_reports_no_degraded_units(self, client):
        mock_t = _translation()
        mock_t.degraded_units = None
        with (
            patch("serving.routers.translation_router.TranslationRepository") as MockRepo,
            patch("serving.routers.translation_router.DocumentRepository") as MockDocRepo,
        ):
            MockRepo.return_value.get.return_value = mock_t
            MockDocRepo.return_value.get_pages.return_value = []
            resp = client.get("/api/v2/documents/DOC_001/translations/TRANS_001")
        assert resp.json()["degraded_units"] is None

    def test_not_found_returns_404(self, client):
        with patch("serving.routers.translation_router.TranslationRepository") as MockRepo:
            MockRepo.return_value.get.return_value = None
            resp = client.get("/api/v2/documents/DOC_001/translations/TRANS_999")
        assert resp.status_code == 404

    def _get_window(self, client, query, mock_t, *, doc_pages=5):
        with (
            patch("serving.routers.translation_router.TranslationRepository") as MockRepo,
            patch("serving.routers.translation_router.DocumentRepository") as MockDocRepo,
        ):
            MockRepo.return_value.get.return_value = mock_t
            MockDocRepo.return_value.count_pages.return_value = doc_pages
            MockDocRepo.return_value.get_pages.return_value = []
            resp = client.get(f"/api/v2/documents/DOC_001/translations/TRANS_001?{query}")
        assert resp.status_code == 200
        return resp.json()

    @staticmethod
    def _element_translation():
        import json

        mock_t = _translation()
        mock_t.translation_mode = "element_based"
        mock_t.translated_elements = json.dumps(
            [{"page_number": p, "text_content": f"Trang {p}"} for p in (1, 2, 3, 4)]
        )
        return mock_t

    def test_page_from_returns_only_that_page_of_elements(self, client):
        data = self._get_window(client, "page_from=3&preview_pages=1", self._element_translation())
        assert data["translated_content"] == "Trang 3"
        assert data["total_pages"] == 4
        assert data["page_from"] == 3
        assert data["page_to"] == 3
        assert data["truncated"] is True

    def test_page_from_past_the_end_is_empty_not_an_error(self, client):
        data = self._get_window(client, "page_from=7&preview_pages=1", self._element_translation())
        assert data["translated_content"] == ""
        assert data["total_pages"] == 4
        assert data["page_to"] is None
        assert data["truncated"] is True

    def test_flat_translation_pages_by_breaks_and_document_total(self, client):
        mock_t = _translation()
        mock_t.translated_content = "\n\n---\n\n".join(f"Trang {p}" for p in (1, 2, 3))
        data = self._get_window(client, "page_from=2&preview_pages=1", mock_t, doc_pages=3)
        assert data["translated_content"] == "Trang 2"
        assert data["total_pages"] == 3
        assert data["page_from"] == 2
        assert data["page_to"] == 2


class TestUploadTranslation:
    def test_success(self, client):
        mock_t = _translation()
        with (
            patch("serving.routers.translation_router.TranslationRepository") as MockRepo,
            patch(
                "serving.routers.translation_router.extract_text_from_upload",
                new=AsyncMock(return_value="Corrected translation"),
            ),
            patch("serving.routers.translation_router.export_service") as mock_exp,
        ):
            MockRepo.return_value.update.return_value = mock_t
            resp = client.post(
                "/api/v2/documents/DOC_001/translations/TRANS_001/upload",
                files={"file": ("fix.txt", b"Corrected translation", "text/plain")},
            )
        assert resp.status_code == 200
        assert resp.json()["id"] == "TRANS_001"

    def test_not_found_returns_404(self, client):
        with (
            patch("serving.routers.translation_router.TranslationRepository") as MockRepo,
            patch(
                "serving.routers.translation_router.extract_text_from_upload",
                new=AsyncMock(return_value="text"),
            ),
        ):
            MockRepo.return_value.update.return_value = None
            resp = client.post(
                "/api/v2/documents/DOC_001/translations/TRANS_999/upload",
                files={"file": ("fix.txt", b"text", "text/plain")},
            )
        assert resp.status_code == 404


class TestDownloadTranslation:
    def test_download_docx_inplace_returns_file(self, client):
        from fastapi.responses import Response

        async def _to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        mock_t = _translation()
        mock_t.translation_mode = "docx_inplace"
        mock_t.translated_file_path = "documents/DOC_001/translations/TRANS_001.docx"
        with (
            patch("serving.routers.translation_router.asyncio.to_thread", side_effect=_to_thread),
            patch("serving.routers.translation_router.export_service") as mock_exp,
            patch(
                "serving.routers.translation_router.build_stored_file_response",
                return_value=Response(content=b"PK-translated"),
            ),
        ):
            mock_exp.get_or_build_translation_export.return_value = (
                mock_t.translated_file_path,
                "translation_VI_Test Doc.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                None,
            )
            with patch("serving.routers.translation_router.TranslationRepository") as MockTransRepo:
                MockTransRepo.return_value.get.return_value = mock_t
                resp = client.get("/api/v2/documents/DOC_001/translations/TRANS_001/download")
        assert resp.status_code == 200
        assert resp.content == b"PK-translated"

    def test_download_element_based_uses_structured_docx(self, client):
        from fastapi.responses import Response

        async def _to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        mock_t = _translation()
        mock_t.translation_mode = "element_based"
        with (
            patch("serving.routers.translation_router.asyncio.to_thread", side_effect=_to_thread),
            patch("serving.routers.translation_router.export_service") as mock_exp,
            patch(
                "serving.routers.translation_router.build_stored_file_response",
                return_value=Response(content=b"PK-test"),
            ),
        ):
            mock_exp.get_or_build_translation_export.return_value = (
                "documents/DOC_001/translations/TRANS_001.docx",
                "translation_VI_Test Doc.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                None,
            )
            with patch("serving.routers.translation_router.TranslationRepository") as MockTransRepo:
                MockTransRepo.return_value.get.return_value = mock_t
                resp = client.get("/api/v2/documents/DOC_001/translations/TRANS_001/download")
        assert resp.status_code == 200

    def test_download_flat_mode(self, client):
        from fastapi.responses import Response

        async def _to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        mock_t = _translation()
        mock_t.translation_mode = "flat"
        with (
            patch("serving.routers.translation_router.asyncio.to_thread", side_effect=_to_thread),
            patch("serving.routers.translation_router.export_service") as mock_exp,
            patch(
                "serving.routers.translation_router.build_stored_file_response",
                return_value=Response(content=b"PK-test"),
            ),
        ):
            mock_exp.get_or_build_translation_export.return_value = (
                "documents/DOC_001/translations/TRANS_001.docx",
                "translation_VI_Test Doc.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                None,
            )
            with patch("serving.routers.translation_router.TranslationRepository") as MockTransRepo:
                MockTransRepo.return_value.get.return_value = mock_t
                resp = client.get(
                    "/api/v2/documents/DOC_001/translations/TRANS_001/download?source=flat"
                )
        assert resp.status_code == 200


class TestTranslationPageView:
    """GET /translations/{tid}/pages/{n}/view — one page of the translation PDF."""

    def _get(self, client, url, *, translation=None, page_pdf=None, error=None):
        with (
            patch("serving.routers.translation_router.export_service") as mock_exp,
            patch("serving.routers.translation_router.TranslationRepository") as MockTransRepo,
        ):
            MockTransRepo.return_value.get.return_value = translation
            if error is not None:
                mock_exp.translation_page_pdf.side_effect = error
            else:
                mock_exp.translation_page_pdf.return_value = page_pdf
            return client.get(url), mock_exp

    def test_returns_one_inline_pdf_page(self, client):
        import fitz

        doc = fitz.open()
        doc.new_page().insert_text((72, 72), "trang 120")
        pdf = doc.tobytes()
        resp, mock_exp = self._get(
            client,
            "/api/v2/documents/DOC_001/translations/TRANS_001/pages/120/view",
            translation=_translation(),
            page_pdf=pdf,
        )
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/pdf"
        assert resp.headers["content-disposition"].startswith("inline")
        assert fitz.open(stream=resp.content, filetype="pdf").page_count == 1
        assert mock_exp.translation_page_pdf.call_args.args[3] == 120

    def test_unknown_translation_is_404(self, client):
        resp, _ = self._get(
            client, "/api/v2/documents/DOC_001/translations/NOPE/pages/1/view", translation=None
        )
        assert resp.status_code == 404

    def test_missing_page_or_output_is_404(self, client):
        resp, _ = self._get(
            client,
            "/api/v2/documents/DOC_001/translations/TRANS_001/pages/999/view",
            translation=_translation(),
            error=FileNotFoundError("Page 999 not found"),
        )
        assert resp.status_code == 404

    def test_no_page_layout_is_409(self, client):
        from services.export_service import PageViewUnavailable

        resp, _ = self._get(
            client,
            "/api/v2/documents/DOC_001/translations/TRANS_001/pages/1/view",
            translation=_translation(),
            error=PageViewUnavailable("flat"),
        )
        assert resp.status_code == 409

    def test_access_denied_returns_403(self, client):
        with patch(
            "serving.routers.translation_router.get_authorized_document",
            side_effect=HTTPException(status_code=403, detail="Access denied"),
        ):
            resp = client.get("/api/v2/documents/DOC_001/translations/TRANS_001/pages/1/view")
        assert resp.status_code == 403


class TestStartTranslationExtractionPrecondition:
    def test_rejected_with_409_before_extraction(self, client):
        from unittest.mock import MagicMock, patch

        doc = MagicMock()
        doc.id = "DOC_001"
        doc.processing_status = "INIT"
        with patch(
            "serving.routers.translation_router.get_authorized_document",
            return_value=doc,
        ):
            resp = client.post("/api/v2/documents/DOC_001/translations", json={})
        assert resp.status_code == 409
        assert "OCR" in resp.json()["detail"]


class TestCancelTranslation:
    def test_pending_without_workflow_marks_failed(self, client, mock_db):
        mock_t = _translation()
        mock_t.status = "PENDING"
        task = MagicMock()
        task.id = "TRANSLATE_1"
        trans_q = MagicMock()
        trans_q.filter.return_value.first.return_value = mock_t
        mock_db.query.return_value = trans_q
        with (
            patch("serving.routers.translation_router.TranslationRepository") as MockRepo,
            patch(
                "services.pipeline.temporal_client.cancel_translation_workflow",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("services.task_manager.TaskManager.fail_latest_open", return_value=task),
        ):
            MockRepo.return_value.get.return_value = mock_t
            resp = client.delete("/api/v2/documents/DOC_001/translations/TRANS_001")
        assert resp.status_code == 200
        assert resp.json()["cancelled"] is True
        assert mock_t.status == "FAILED"

    def test_nothing_open_returns_409(self, client, mock_db):
        mock_t = _translation()
        mock_t.status = "COMPLETED"
        trans_q = MagicMock()
        trans_q.filter.return_value.first.return_value = mock_t
        mock_db.query.return_value = trans_q
        with (
            patch("serving.routers.translation_router.TranslationRepository") as MockRepo,
            patch(
                "services.pipeline.temporal_client.cancel_translation_workflow",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("services.task_manager.TaskManager.fail_latest_open", return_value=None),
        ):
            MockRepo.return_value.get.return_value = mock_t
            resp = client.delete("/api/v2/documents/DOC_001/translations/TRANS_001")
        assert resp.status_code == 409
