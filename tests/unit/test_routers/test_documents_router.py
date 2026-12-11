from unittest.mock import AsyncMock, MagicMock, mock_open, patch

import pytest
from fastapi import HTTPException


def _doc(doc_id="DOC_001", user_id="USR_001"):
    d = MagicMock()
    d.id = doc_id
    d.title = "Test Doc"
    d.original_filename = "test.pdf"
    d.format = "pdf"
    d.file_type = "pdf"
    d.total_pages = 5
    d.processing_status = "EXTRACTED"
    d.source_language = "en"
    d.user_id = user_id
    d.file_path = None
    d.created_at = None
    d.updated_at = None
    d.review_status = "APPROVED"
    d.sync_status = "SYNCED"
    d.library_record_id = "LIB-1"
    d.digest_length = "detailed"
    return d


def _dt():
    dt = MagicMock()
    dt.ocr_content = "Raw OCR text"
    dt.normalized_content = "Normalized text"
    dt.ocr_content_key = None
    dt.normalized_content_key = None
    return dt


class TestUploadDocument:
    def test_success_returns_201(self, client):
        mock_doc = _doc()

        async def _to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        with (
            patch("serving.routers.documents_router._doc_svc") as mock_svc,
            patch("serving.routers.documents_router.os.makedirs"),
            patch("serving.routers.documents_router.asyncio.to_thread", side_effect=_to_thread),
            patch("serving.routers.documents_router.DocumentRepository") as MockRepo,
            patch("builtins.open", mock_open()),
        ):
            MockRepo.return_value.count_for_user.return_value = 0
            mock_svc.upload_document.return_value = mock_doc
            resp = client.post(
                "/api/v2/documents/upload",
                files={"file": ("test.pdf", b"%PDF-1.4", "application/pdf")},
                data={"title": "Test Doc"},
            )
        assert resp.status_code == 201
        assert resp.json()["document_id"] == "DOC_001"
        mock_svc.upload_document.assert_called_once()

    def test_unsupported_type_returns_400(self, client):
        with (
            patch("serving.routers.documents_router.os.makedirs"),
            patch("serving.routers.documents_router.DocumentRepository") as MockRepo,
        ):
            MockRepo.return_value.count_for_user.return_value = 0
            resp = client.post(
                "/api/v2/documents/upload",
                files={"file": ("virus.exe", b"binary", "application/octet-stream")},
            )
        assert resp.status_code == 400

    def test_djvu_upload_is_converted_instead_of_rejected(self, client):
        """Russian library scans arrive as DjVu; extraction reads the PDF."""
        mock_doc = _doc()

        async def _to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        with (
            patch("serving.routers.documents_router._doc_svc") as mock_svc,
            patch("serving.routers.documents_router.os.makedirs"),
            patch("serving.routers.documents_router.asyncio.to_thread", side_effect=_to_thread),
            patch("serving.routers.documents_router.DocumentRepository") as MockRepo,
            patch("serving.routers.documents_router.convert_upload") as mock_convert,
            patch("builtins.open", mock_open()),
        ):
            MockRepo.return_value.count_for_user.return_value = 0
            mock_svc.upload_document.return_value = mock_doc
            mock_convert.side_effect = lambda path: path[: -len(".djvu")] + ".pdf"
            resp = client.post(
                "/api/v2/documents/upload",
                files={"file": ("scan.djvu", b"AT&TFORM", "image/vnd.djvu")},
            )

        assert resp.status_code == 201
        mock_convert.assert_called_once()
        stored = mock_svc.upload_document.call_args.kwargs["file_path_on_disk"]
        assert stored.endswith(".pdf")
        # The row still shows what the user picked.
        assert mock_svc.upload_document.call_args.kwargs["original_filename"] == "scan.djvu"

    def test_conversion_failure_returns_400_with_the_reason(self, client):
        async def _to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        with (
            patch("serving.routers.documents_router._doc_svc"),
            patch("serving.routers.documents_router.os.makedirs"),
            patch("serving.routers.documents_router.asyncio.to_thread", side_effect=_to_thread),
            patch("serving.routers.documents_router.DocumentRepository") as MockRepo,
            patch("serving.routers.documents_router.convert_upload") as mock_convert,
            patch("builtins.open", mock_open()),
        ):
            MockRepo.return_value.count_for_user.return_value = 0
            mock_convert.side_effect = RuntimeError("needs 'ddjvu' (apt install djvulibre-bin)")
            resp = client.post(
                "/api/v2/documents/upload",
                files={"file": ("scan.djvu", b"AT&TFORM", "image/vnd.djvu")},
            )

        assert resp.status_code == 400
        assert "djvulibre-bin" in resp.json()["detail"]

    def test_upload_auto_triggers_extraction(self, client):
        """Uploading a document must kick off OCR/extraction immediately —
        the user shouldn't need a second click (or the FE a second call)."""
        mock_doc = _doc()

        async def _to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        with (
            patch("serving.routers.documents_router._doc_svc") as mock_svc,
            patch("serving.routers.documents_router.os.makedirs"),
            patch("serving.routers.documents_router.asyncio.to_thread", side_effect=_to_thread),
            patch("serving.routers.documents_router.DocumentRepository") as MockRepo,
            patch("builtins.open", mock_open()),
        ):
            MockRepo.return_value.count_for_user.return_value = 0
            mock_svc.upload_document.return_value = mock_doc
            mock_svc.submit_extraction_async = AsyncMock(return_value=("EXTRACT_007", False))
            resp = client.post(
                "/api/v2/documents/upload",
                files={"file": ("test.pdf", b"%PDF-1.4", "application/pdf")},
            )
        assert resp.status_code == 201
        mock_svc.submit_extraction_async.assert_awaited_once()
        assert mock_svc.submit_extraction_async.await_args.args[1] == "DOC_001"
        assert resp.json()["extract_task_id"] == "EXTRACT_007"

    def test_upload_survives_extraction_submit_failure(self, client):
        """A Temporal outage must not fail the upload itself — the document
        is saved and OCR can be started manually later."""
        mock_doc = _doc()

        async def _to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        with (
            patch("serving.routers.documents_router._doc_svc") as mock_svc,
            patch("serving.routers.documents_router.os.makedirs"),
            patch("serving.routers.documents_router.asyncio.to_thread", side_effect=_to_thread),
            patch("serving.routers.documents_router.DocumentRepository") as MockRepo,
            patch("builtins.open", mock_open()),
        ):
            MockRepo.return_value.count_for_user.return_value = 0
            mock_svc.upload_document.return_value = mock_doc
            mock_svc.submit_extraction_async = AsyncMock(side_effect=RuntimeError("temporal down"))
            resp = client.post(
                "/api/v2/documents/upload",
                files={"file": ("test.pdf", b"%PDF-1.4", "application/pdf")},
            )
        assert resp.status_code == 201
        assert resp.json()["extract_task_id"] is None


class TestStartExtraction:
    def test_success(self, client):
        with patch("serving.routers.documents_router._doc_svc") as mock_svc:
            mock_svc.submit_extraction_async = AsyncMock(return_value=("TASK_001", False))
            resp = client.post("/api/v2/documents/DOC_001/extract")
        assert resp.status_code == 200
        assert resp.json()["task_id"] == "TASK_001"

    def test_document_not_found_returns_404(self, client):
        with patch("serving.routers.documents_router._doc_svc") as mock_svc:
            mock_svc.submit_extraction_async = AsyncMock(side_effect=ValueError("Not found"))
            resp = client.post("/api/v2/documents/DOC_999/extract")
        assert resp.status_code == 404


class TestListDocuments:
    def test_member_sees_own_docs(self, client):
        mock_doc = _doc()
        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            mock_repo = MagicMock()
            MockRepo.return_value = mock_repo
            mock_repo.list_for_user.return_value = [mock_doc]
            mock_repo.count_for_user.return_value = 1
            resp = client.get("/api/v2/documents")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 1
        assert data["page"] == 1
        assert data["total_pages"] == 1
        assert len(data["items"]) == 1
        assert data["items"][0]["id"] == "DOC_001"
        # The list shows each document's sign-off and library sync state.
        assert data["items"][0]["review_status"] == "APPROVED"
        assert data["items"][0]["sync_status"] == "SYNCED"
        assert data["items"][0]["library_record_id"] == "LIB-1"
        # ...and the digest length it was (or will be) digested at.
        assert data["items"][0]["digest_length"] == "detailed"

    def test_admin_sees_all_docs(self, admin_client):
        mock_doc = _doc()
        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            mock_repo = MagicMock()
            MockRepo.return_value = mock_repo
            mock_repo.list.return_value = [mock_doc]
            mock_repo.count.return_value = 1
            resp = admin_client.get("/api/v2/documents")
        assert resp.status_code == 200
        mock_repo.list.assert_called_once()
        assert resp.json()["total"] == 1

    def test_pagination_total_pages_calculation(self, client):
        docs = [_doc(f"DOC_{i:03d}") for i in range(5)]
        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            mock_repo = MagicMock()
            MockRepo.return_value = mock_repo
            mock_repo.list_for_user.return_value = docs
            mock_repo.count_for_user.return_value = 23
            resp = client.get("/api/v2/documents?page=2&limit=5")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 23
        assert data["page"] == 2
        assert data["total_pages"] == 5  # ceil(23/5)
        assert data["limit"] == 5

    def test_page_param_accepted(self, client):
        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            mock_repo = MagicMock()
            MockRepo.return_value = mock_repo
            mock_repo.list_for_user.return_value = []
            mock_repo.count_for_user.return_value = 0
            resp = client.get("/api/v2/documents?page=3&limit=10")
        assert resp.status_code == 200


class TestGetDocument:
    def test_success(self, client):
        mock_doc = _doc()
        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            MockRepo.return_value.get.return_value = mock_doc
            MockRepo.return_value.page_quality_summary.return_value = {
                "counts": {"ok": 5},
                "reocr_pages": [],
            }
            resp = client.get("/api/v2/documents/DOC_001")
        assert resp.status_code == 200
        assert resp.json()["id"] == "DOC_001"

    def test_not_found_returns_404(self, client):
        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            MockRepo.return_value.get.return_value = None
            resp = client.get("/api/v2/documents/DOC_999")
        assert resp.status_code == 404

    def test_other_users_doc_returns_403(self, client):
        with patch(
            "serving.routers.documents_router.get_authorized_document",
            side_effect=HTTPException(status_code=403, detail="Access denied"),
        ):
            resp = client.get("/api/v2/documents/DOC_001")
        assert resp.status_code == 403


class TestGetDocumentText:
    def test_success(self, client):
        mock_doc = _doc()
        mock_dt = _dt()
        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            mock_repo = MagicMock()
            MockRepo.return_value = mock_repo
            mock_repo.get.return_value = mock_doc
            mock_repo.get_digitized_text.return_value = mock_dt
            mock_repo.get_pages.return_value = []
            resp = client.get("/api/v2/documents/DOC_001/text")
        assert resp.status_code == 200
        assert resp.json()["ocr_content"] == "Raw OCR text"
        assert resp.json()["normalized_content"] == "Normalized text"

    def test_document_not_found_returns_404(self, client):
        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            MockRepo.return_value.get.return_value = None
            resp = client.get("/api/v2/documents/DOC_999/text")
        assert resp.status_code == 404

    def test_access_denied_returns_403(self, client):
        with patch(
            "serving.routers.documents_router.get_authorized_document",
            side_effect=HTTPException(status_code=403, detail="Access denied"),
        ):
            resp = client.get("/api/v2/documents/DOC_001/text")
        assert resp.status_code == 403

    def test_preview_pages_fetches_only_requested_pages(self, client):
        """preview_pages must limit the DB fetch, not just truncate after
        loading every page (the bug behind the 'slow analysis load' report)."""
        mock_doc = _doc()
        mock_dt = _dt()
        preview_rows = [
            MagicMock(page_number=1, markdown_content="Page one"),
            MagicMock(page_number=2, markdown_content="Page two"),
        ]
        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            mock_repo = MagicMock()
            MockRepo.return_value = mock_repo
            mock_repo.get.return_value = mock_doc
            mock_repo.get_digitized_text.return_value = mock_dt
            mock_repo.count_pages.return_value = 800
            mock_repo.get_pages.return_value = preview_rows
            resp = client.get("/api/v2/documents/DOC_001/text?preview_pages=2")

        assert resp.status_code == 200
        mock_repo.get_pages.assert_called_once_with("DOC_001", limit=2)
        data = resp.json()
        assert data["total_pages"] == 800
        assert data["truncated"] is True

    def test_no_preview_pages_fetches_all_pages(self, client):
        mock_doc = _doc()
        mock_dt = _dt()
        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            mock_repo = MagicMock()
            MockRepo.return_value = mock_repo
            mock_repo.get.return_value = mock_doc
            mock_repo.get_digitized_text.return_value = mock_dt
            mock_repo.get_pages.return_value = []
            resp = client.get("/api/v2/documents/DOC_001/text")

        assert resp.status_code == 200
        mock_repo.get_pages.assert_called_once_with("DOC_001")
        mock_repo.count_pages.assert_not_called()

    def _get_window(self, client, query, *, total=5, rows=(), normalized=None):
        mock_dt = _dt()
        if normalized is not None:
            mock_dt.normalized_content = normalized
        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            mock_repo = MagicMock()
            MockRepo.return_value = mock_repo
            mock_repo.get.return_value = _doc()
            mock_repo.get_digitized_text.return_value = mock_dt
            mock_repo.count_pages.return_value = total
            mock_repo.get_pages.return_value = list(rows)
            resp = client.get(f"/api/v2/documents/DOC_001/text?{query}")
        assert resp.status_code == 200
        return mock_repo, resp.json()

    def test_page_from_fetches_one_page_with_an_offset(self, client):
        normalized = "\n\n---\n\n".join(f"Norm {i}" for i in range(1, 6))
        rows = [MagicMock(page_number=3, markdown_content="Page three")]
        mock_repo, data = self._get_window(
            client, "page_from=3&preview_pages=1", rows=rows, normalized=normalized
        )
        mock_repo.get_pages.assert_called_once_with("DOC_001", limit=1, offset=2)
        assert data["ocr_content"] == "Page three"
        assert data["normalized_content"] == "Norm 3"
        assert data["total_pages"] == 5
        assert data["page_from"] == 3
        assert data["page_to"] == 3
        assert data["truncated"] is True

    def test_page_from_past_the_end_is_empty_not_an_error(self, client):
        normalized = "\n\n---\n\n".join(f"Norm {i}" for i in range(1, 6))
        mock_repo, data = self._get_window(
            client, "page_from=9&preview_pages=1", normalized=normalized
        )
        mock_repo.get_pages.assert_not_called()
        assert data["ocr_content"] == ""
        assert data["normalized_content"] == ""
        assert data["total_pages"] == 5
        assert data["page_from"] == 9
        assert data["page_to"] is None
        assert data["truncated"] is True

    def test_first_page_window_reports_its_range(self, client):
        rows = [MagicMock(page_number=i, markdown_content=f"P{i}") for i in (1, 2)]
        _, data = self._get_window(client, "preview_pages=2", rows=rows)
        assert data["page_from"] == 1
        assert data["page_to"] == 2

    def test_page_from_must_be_positive(self, client):
        resp = client.get("/api/v2/documents/DOC_001/text?page_from=0&preview_pages=1")
        assert resp.status_code == 422


class TestDownloadDocumentText:
    def test_download_docx_returns_original_file(self, client):
        from fastapi.responses import Response

        async def _to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        mock_doc = _doc()
        mock_doc.format = "docx"
        mock_doc.original_filename = "report.docx"
        mock_doc.file_path = "documents/DOC_001/original/report.docx"
        with (
            patch("serving.routers.documents_router.asyncio.to_thread", side_effect=_to_thread),
            patch("serving.routers.documents_router.export_service") as mock_exp,
            patch(
                "serving.routers.documents_router.build_stored_file_response",
                return_value=Response(content=b"PK-original-docx"),
            ),
        ):
            mock_exp.get_or_build_ocr_export.return_value = (
                mock_doc.file_path,
                "report.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                None,
            )
            with patch(
                "serving.routers.documents_router.get_authorized_document",
                return_value=mock_doc,
            ):
                resp = client.get("/api/v2/documents/DOC_001/text/download")
        assert resp.status_code == 200
        assert resp.content == b"PK-original-docx"

    def test_download_docx_can_force_extracted_export(self, client):
        from fastapi.responses import Response

        async def _to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        mock_doc = _doc()
        mock_doc.format = "docx"
        with (
            patch("serving.routers.documents_router.asyncio.to_thread", side_effect=_to_thread),
            patch("serving.routers.documents_router.export_service") as mock_exp,
            patch(
                "serving.routers.documents_router.build_stored_file_response",
                return_value=Response(content=b"PK-test"),
            ),
        ):
            mock_exp.get_or_build_ocr_export.return_value = (
                "documents/DOC_001/exports/ocr_markdown.docx",
                "ocr_Test Doc.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                None,
            )
            with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
                MockRepo.return_value.get.return_value = mock_doc
                resp = client.get(
                    "/api/v2/documents/DOC_001/text/download?source=extracted&type=ocr"
                )
        assert resp.status_code == 200

    def test_download_ocr_returns_docx(self, client):
        from fastapi.responses import Response

        async def _to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        mock_doc = _doc()
        with (
            patch("serving.routers.documents_router.asyncio.to_thread", side_effect=_to_thread),
            patch("serving.routers.documents_router.export_service") as mock_exp,
            patch(
                "serving.routers.documents_router.build_stored_file_response",
                return_value=Response(content=b"PK-test"),
            ),
        ):
            mock_exp.get_or_build_ocr_export.return_value = (
                "documents/DOC_001/exports/ocr_markdown.docx",
                "ocr_Test Doc.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                None,
            )
            with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
                MockRepo.return_value.get.return_value = mock_doc
                resp = client.get("/api/v2/documents/DOC_001/text/download?type=ocr")
        assert resp.status_code == 200

    def test_download_export_crash_is_logged(self, client, caplog):
        """DOC_004 regression: a 500 on export left no traceback in the logs."""

        async def _to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        with (
            patch("serving.routers.documents_router.asyncio.to_thread", side_effect=_to_thread),
            patch("serving.routers.documents_router.export_service") as mock_exp,
            patch("serving.routers.documents_router.DocumentRepository") as MockRepo,
            caplog.at_level("ERROR", logger="serving.routers.documents_router"),
        ):
            MockRepo.return_value.get.return_value = _doc()
            mock_exp.get_or_build_ocr_export.side_effect = RuntimeError("span not rectangular")
            resp = client.get("/api/v2/documents/DOC_001/text/download?type=ocr")

        assert resp.status_code == 500
        assert any(r.exc_info for r in caplog.records), "export failure must log a traceback"

    def test_download_normalized_returns_docx(self, client):
        from fastapi.responses import Response

        async def _to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        mock_doc = _doc()
        with (
            patch("serving.routers.documents_router.asyncio.to_thread", side_effect=_to_thread),
            patch("serving.routers.documents_router.export_service") as mock_exp,
            patch(
                "serving.routers.documents_router.build_stored_file_response",
                return_value=Response(content=b"PK-test"),
            ),
        ):
            mock_exp.get_or_build_ocr_export.return_value = (
                "documents/DOC_001/exports/normalized_markdown.docx",
                "normalized_Test Doc.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                None,
            )
            with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
                MockRepo.return_value.get.return_value = mock_doc
                resp = client.get("/api/v2/documents/DOC_001/text/download?type=normalized")
        assert resp.status_code == 200

    def test_no_extracted_text_returns_404(self, client):
        mock_doc = _doc()

        async def _to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        with (
            patch("serving.routers.documents_router.asyncio.to_thread", side_effect=_to_thread),
            patch("serving.routers.documents_router.export_service") as mock_exp,
        ):
            mock_exp.get_or_build_ocr_export.side_effect = ValueError("No extracted text found")
            with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
                MockRepo.return_value.get.return_value = mock_doc
                resp = client.get("/api/v2/documents/DOC_001/text/download")
        assert resp.status_code == 404

    def test_access_denied_returns_403(self, client):
        with patch(
            "serving.routers.documents_router.get_authorized_document",
            side_effect=HTTPException(status_code=403, detail="Access denied"),
        ):
            resp = client.get("/api/v2/documents/DOC_001/text/download")
        assert resp.status_code == 403

    def test_build_stored_file_response_is_threaded(self, client):
        """build_stored_file_response does a blocking MinIO existence check —
        it must run via asyncio.to_thread, not directly on the event loop."""
        from fastapi.responses import Response

        async def _to_thread(fn, *args, **kwargs):
            return fn(*args, **kwargs)

        mock_doc = _doc()
        with (
            patch(
                "serving.routers.documents_router.asyncio.to_thread", side_effect=_to_thread
            ) as mock_to_thread,
            patch("serving.routers.documents_router.export_service") as mock_exp,
            patch(
                "serving.routers.documents_router.build_stored_file_response",
                return_value=Response(content=b"data"),
            ) as mock_build_resp,
            patch(
                "serving.routers.documents_router.get_authorized_document",
                return_value=mock_doc,
            ),
        ):
            mock_exp.get_or_build_ocr_export.return_value = (
                "documents/DOC_001/exports/ocr_auto.docx",
                "ocr_Test Doc.docx",
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                None,
            )
            resp = client.get("/api/v2/documents/DOC_001/text/download")

        assert resp.status_code == 200
        threaded_targets = [c.args[0] for c in mock_to_thread.call_args_list]
        assert mock_build_resp in threaded_targets


def _one_page_pdf() -> bytes:
    import fitz

    doc = fitz.open()
    doc.new_page().insert_text((72, 72), "page 2")
    data = doc.tobytes()
    doc.close()
    return data


class TestOcrPageView:
    """GET /text/pages/{n}/view — one page of the OCR PDF for the result viewer."""

    def test_returns_one_inline_pdf_page(self, client):
        import fitz

        with patch("serving.routers.documents_router.export_service") as mock_exp:
            mock_exp.ocr_page_pdf.return_value = _one_page_pdf()
            resp = client.get("/api/v2/documents/DOC_001/text/pages/2/view")

        assert resp.status_code == 200
        assert resp.headers["content-type"] == "application/pdf"
        assert resp.headers["content-disposition"].startswith("inline")
        assert fitz.open(stream=resp.content, filetype="pdf").page_count == 1
        assert mock_exp.ocr_page_pdf.call_args.args[2] == 2

    def test_missing_page_is_404(self, client):
        with patch("serving.routers.documents_router.export_service") as mock_exp:
            mock_exp.ocr_page_pdf.side_effect = FileNotFoundError("Page 9 not found")
            resp = client.get("/api/v2/documents/DOC_001/text/pages/9/view")
        assert resp.status_code == 404

    def test_word_source_is_409(self, client):
        from services.export_service import PageViewUnavailable

        with patch("serving.routers.documents_router.export_service") as mock_exp:
            mock_exp.ocr_page_pdf.side_effect = PageViewUnavailable("Word document")
            resp = client.get("/api/v2/documents/DOC_001/text/pages/1/view")
        assert resp.status_code == 409

    def test_page_zero_is_rejected(self, client):
        assert client.get("/api/v2/documents/DOC_001/text/pages/0/view").status_code == 422

    def test_unknown_document_is_404(self, client):
        assert client.get("/api/v2/documents/DOC_999/text/pages/1/view").status_code == 404

    def test_access_denied_returns_403(self, client):
        with patch(
            "serving.routers.documents_router.get_authorized_document",
            side_effect=HTTPException(status_code=403, detail="Access denied"),
        ):
            resp = client.get("/api/v2/documents/DOC_001/text/pages/1/view")
        assert resp.status_code == 403


class TestUploadDocumentText:
    def test_success(self, client):
        mock_doc = _doc()
        mock_dt = _dt()
        with (
            patch("serving.routers.documents_router.DocumentRepository") as MockRepo,
            patch(
                "serving.routers.documents_router.extract_text_from_upload",
                new=AsyncMock(return_value="Corrected text"),
            ),
            patch("serving.routers.documents_router.export_service") as mock_exp,
        ):
            mock_repo = MagicMock()
            MockRepo.return_value = mock_repo
            mock_repo.get.return_value = mock_doc
            mock_repo.get_digitized_text.return_value = mock_dt
            mock_repo.update_digitized_text.return_value = mock_dt
            resp = client.post(
                "/api/v2/documents/DOC_001/text/upload",
                files={"file": ("fix.txt", b"Corrected text", "text/plain")},
            )
        assert resp.status_code == 200
        assert resp.json()["document_id"] == "DOC_001"

    def test_no_digitized_text_returns_409(self, client):
        mock_doc = _doc()
        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            mock_repo = MagicMock()
            MockRepo.return_value = mock_repo
            mock_repo.get.return_value = mock_doc
            mock_repo.get_digitized_text.return_value = None
            resp = client.post(
                "/api/v2/documents/DOC_001/text/upload",
                files={"file": ("fix.txt", b"text", "text/plain")},
            )
        assert resp.status_code == 409


class TestGetDocumentPages:
    def test_success(self, client):
        mock_doc = _doc()
        mock_page = MagicMock()
        mock_page.id = "PAGE_001"
        mock_page.page_number = 1
        mock_page.markdown_content = "# Heading"
        mock_page.image_width = 800
        mock_page.image_height = 1200
        mock_page.ocr_quality = "ok"
        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            mock_repo = MagicMock()
            MockRepo.return_value = mock_repo
            mock_repo.get.return_value = mock_doc
            mock_repo.get_pages.return_value = [mock_page]
            resp = client.get("/api/v2/documents/DOC_001/pages")
        assert resp.status_code == 200
        assert len(resp.json()) == 1
        assert resp.json()[0]["page_number"] == 1

    def test_access_denied_returns_403(self, client):
        with patch(
            "serving.routers.documents_router.get_authorized_document",
            side_effect=HTTPException(status_code=403, detail="Access denied"),
        ):
            resp = client.get("/api/v2/documents/DOC_001/pages")
        assert resp.status_code == 403


class TestGetDocumentElements:
    def test_success(self, client, mock_db):
        mock_doc = _doc()
        mock_elem = MagicMock()
        mock_elem.id = "ELEM_001"
        mock_elem.label = "title"
        mock_elem.text_content = "Title text"
        mock_elem.bbox_x1 = 10.0
        mock_elem.bbox_y1 = 20.0
        mock_elem.bbox_x2 = 100.0
        mock_elem.bbox_y2 = 50.0
        mock_elem.bbox_norm_x1 = None
        mock_elem.page_id = "PAGE_001"
        mock_elem.sequence_order = 1
        mock_elem.crop_image_base64 = None

        mock_page = MagicMock()
        mock_page.page_number = 1
        mock_db.query.return_value.filter.return_value.first.return_value = mock_page

        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            mock_repo = MagicMock()
            MockRepo.return_value = mock_repo
            mock_repo.get.return_value = mock_doc
            mock_repo.get_elements.return_value = [mock_elem]
            resp = client.get("/api/v2/documents/DOC_001/elements")
        assert resp.status_code == 200
        assert len(resp.json()) == 1
        assert resp.json()[0]["label"] == "title"

    def test_filter_by_label(self, client, mock_db):
        mock_doc = _doc()
        mock_db.query.return_value.filter.return_value.first.return_value = None
        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            mock_repo = MagicMock()
            MockRepo.return_value = mock_repo
            mock_repo.get.return_value = mock_doc
            mock_repo.get_elements.return_value = []
            resp = client.get("/api/v2/documents/DOC_001/elements?label=title")
        assert resp.status_code == 200
        mock_repo.get_elements.assert_called_once_with("DOC_001", label="title")


class TestDeleteDocument:
    def test_success_returns_204(self, client, mock_db):
        mock_doc = _doc()
        with (
            patch("serving.routers.documents_router.DocumentRepository") as MockRepo,
            patch("serving.routers.documents_router.delete_document_cascade") as mock_delete,
            patch("serving.routers.documents_router.export_service") as mock_exp,
            # Unpatched, this reached the developer's real Temporal server and
            # terminated a live extraction. See tests/conftest.py.
            patch(
                "serving.routers.documents_router.terminate_document_workflows",
                new=AsyncMock(),
            ),
            patch(
                "serving.routers.documents_router.get_authorized_document",
                return_value=mock_doc,
            ),
        ):
            mock_repo = MagicMock()
            MockRepo.return_value = mock_repo
            mock_delete.return_value = True
            resp = client.delete("/api/v2/documents/DOC_001")
        assert resp.status_code == 204
        mock_delete.assert_called_once_with("DOC_001")

    def test_not_found_returns_404(self, client):
        with patch(
            "serving.routers.documents_router.get_authorized_document",
            side_effect=HTTPException(status_code=404, detail="Document not found"),
        ):
            resp = client.delete("/api/v2/documents/DOC_999")
        assert resp.status_code == 404

    def test_access_denied_returns_403(self, client):
        with patch(
            "serving.routers.documents_router.get_authorized_document",
            side_effect=HTTPException(status_code=403, detail="Access denied"),
        ):
            resp = client.delete("/api/v2/documents/DOC_001")
        assert resp.status_code == 403


class TestDeleteDocumentTerminatesWorkflows:
    def test_delete_terminates_temporal_workflows_before_cascade(self, client):
        mock_doc = _doc()
        calls = []
        with (
            patch("serving.routers.documents_router.DocumentRepository"),
            patch(
                "serving.routers.documents_router.delete_document_cascade",
                side_effect=lambda _id: calls.append("cascade") or True,
            ),
            patch("serving.routers.documents_router.export_service"),
            patch(
                "serving.routers.documents_router.get_authorized_document",
                return_value=mock_doc,
            ),
            patch(
                "serving.routers.documents_router.terminate_document_workflows",
                new=AsyncMock(side_effect=lambda _id: calls.append("terminate")),
            ) as mock_term,
        ):
            resp = client.delete("/api/v2/documents/DOC_001")
        assert resp.status_code == 204
        mock_term.assert_awaited_once_with("DOC_001")
        # workflows must be dead BEFORE their rows/files vanish under them
        assert calls == ["terminate", "cascade"]


class TestReviewSyncFilters:
    """The sync page: approved documents, optionally only the synced ones."""

    def test_list_passes_the_filters_to_the_repository(self, client):
        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            repo = MockRepo.return_value
            repo.list_for_user.return_value = [_doc()]
            repo.count_for_user.return_value = 1
            resp = client.get("/api/v2/documents?review_status=APPROVED&sync_status=SYNCED")

        assert resp.status_code == 200
        filters = {"review_status": "APPROVED", "sync_status": "SYNCED"}
        assert repo.list_for_user.call_args.kwargs.items() >= filters.items()
        assert repo.count_for_user.call_args.kwargs.items() >= filters.items()

    def test_search_passes_the_filters_to_the_service(self, client):
        with patch("serving.routers.search_router._svc") as svc:
            svc.search.return_value = {"items": [], "total": 0, "query": "power"}
            resp = client.get("/api/v2/search?q=power&review_status=APPROVED&sync_status=SYNCED")

        assert resp.status_code == 200
        kwargs = svc.search.call_args.kwargs
        assert (kwargs["review_status"], kwargs["sync_status"]) == ("APPROVED", "SYNCED")

    @pytest.mark.parametrize(
        "url",
        [
            "/api/v2/documents?review_status=DONE",
            "/api/v2/documents?sync_status=yes",
            "/api/v2/search?q=x&sync_status=synced",
        ],
    )
    def test_unknown_values_are_rejected(self, client, url):
        assert client.get(url).status_code == 422


class TestGetPageImage:
    """One page is looked up by number; the document's other pages are never loaded."""

    def test_streams_the_stored_image_of_that_page_only(self, client):
        from fastapi.responses import Response

        page = MagicMock(page_number=3, image_key="documents/DOC_001/pages/3.jpg")
        with (
            patch("serving.routers.documents_router.DocumentRepository") as MockRepo,
            patch("services.object_storage.get_object_storage") as storage,
            patch(
                "serving.routers.documents_router.build_stored_file_response",
                return_value=Response(content=b"jpg", media_type="image/jpeg"),
            ) as build,
        ):
            MockRepo.return_value.get_page.return_value = page
            storage.return_value.exists.return_value = True
            resp = client.get("/api/v2/documents/DOC_001/pages/3/image")
        assert resp.status_code == 200
        MockRepo.return_value.get_page.assert_called_once_with("DOC_001", 3)
        MockRepo.return_value.get_pages.assert_not_called()
        assert build.call_args.args[0] == "documents/DOC_001/pages/3.jpg"

    def test_missing_page_is_404(self, client):
        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            MockRepo.return_value.get_page.return_value = None
            resp = client.get("/api/v2/documents/DOC_001/pages/9/image")
        assert resp.status_code == 404
