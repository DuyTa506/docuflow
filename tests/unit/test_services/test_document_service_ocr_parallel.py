"""Regression tests for parallel scanned-page OCR extraction.

Guards against reintroducing the OcrExtractor.page_result race: a single
shared OcrExtractor instance stashes its result on `self.page_result`, so
reusing one instance across concurrent extract_page() calls would let a
faster page's result clobber a slower page's before it's read back.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


def _session_cm(mock_session):
    cm = MagicMock()
    cm.__enter__ = MagicMock(return_value=mock_session)
    cm.__exit__ = MagicMock(return_value=False)
    return cm


class TestOcrPageParallelExtraction:
    @pytest.mark.asyncio
    async def test_fresh_extractor_per_page_and_order_preserved(self):
        from services.document_service import DocumentService

        # Page 1 is the slowest — if the old shared-instance bug were still
        # present, its result could get clobbered by page 2/3 finishing first.
        delays = {1: 0.03, 2: 0.01, 3: 0.02}
        created_instances = []

        page_store = []  # (page_number, markdown) persisted per page

        class FakeOcrExtractor:
            def __init__(self, client, file_path):
                self.client = client
                self.file_path = file_path
                self.page_result = None
                self.recovered = False
                created_instances.append(self)

            async def extract_page(self, page_number):
                await asyncio.sleep(delays[page_number])
                result = MagicMock()
                result.page_number = page_number
                result.markdown = f"page{page_number}"
                result.layout_elements = []
                self.page_result = result
                return []

        mock_session = MagicMock()
        mock_doc = MagicMock()
        mock_doc.source_language = "en"
        mock_doc.quality_report = None

        def query_side_effect(*args):
            q = MagicMock()
            if len(args) == 2:
                # (Page.page_number, Page.markdown_content) — final assembly
                # reads persisted pages back from the DB in page order.
                q.filter.return_value.order_by.return_value.all.return_value = sorted(page_store)
            else:
                model = args[0] if args else None
                if model is FakeDigitizedText:
                    # Upsert path: no existing DigitizedText → insert FakeDigitizedText
                    q.filter.return_value.order_by.return_value.first.return_value = None
                    q.filter.return_value.first.return_value = None
                else:
                    q.filter.return_value.first.return_value = mock_doc
                    q.filter.return_value.all.return_value = []
                    q.filter.return_value.order_by.return_value.all.return_value = []
            return q

        mock_session.query.side_effect = query_side_effect
        mock_db_manager = MagicMock()
        mock_db_manager.session.side_effect = lambda: _session_cm(mock_session)

        captured = {}

        class FakeDigitizedText:
            document_id = MagicMock()
            created_at = MagicMock()

            def __init__(self, **kwargs):
                for key, value in kwargs.items():
                    setattr(self, key, value)

            def __setattr__(self, key, value):
                captured[key] = value
                object.__setattr__(self, key, value)

        with (
            patch(
                "services.extractors.docling_pdf_extractor.DoclingPdfExtractor"
            ) as MockPdfExtractor,
            patch(
                "services.extractors.docling_pdf_extractor.classify_pages",
                return_value={1: "scanned", 2: "scanned", 3: "scanned"},
            ),
            patch("services.extractors.ocr_extractor.OcrExtractor", FakeOcrExtractor),
            patch("services.storage_service.DocumentStorageService") as MockStorage,
            patch("openai.AsyncOpenAI"),
            patch("services.document_service.DigitizedText", FakeDigitizedText),
            patch("services.task_manager.task_manager.submit", return_value="TASK_X"),
            # Extraction auto-submits a tree build; it is durable (Temporal)
            # now and irrelevant to page-parallelism assertions.
            patch("services.stage_dispatch.submit_stage", new_callable=AsyncMock),
            patch(
                "services.export_service.export_service.cache_ocr_exports_after_extract",
                new_callable=AsyncMock,
            ),
            patch("data.repositories.DocumentRepository") as MockRepo,
        ):
            MockPdfExtractor.return_value._doc = MagicMock()
            MockRepo.return_value.count_elements.return_value = 0
            MockStorage.return_value.save_page_result = MagicMock(
                side_effect=lambda document_id, page_result, page_type: page_store.append(
                    (page_result.page_number, page_result.markdown)
                )
            )

            svc = DocumentService()
            await svc._run_extraction_body(
                "DOC_TEST",
                file_path="/tmp/fake.pdf",
                fmt="pdf",
                total_pages=3,
                task_id=None,
                db_manager=mock_db_manager,
            )

        assert len(created_instances) == 3, "expected one OcrExtractor per scanned page"

        ocr_content = captured.get("ocr_content") or ""
        assert ocr_content.index("page1") < ocr_content.index("page2") < ocr_content.index("page3")


class TestDegenerateOcrPageIsSkipped:
    @pytest.mark.asyncio
    async def test_one_degenerate_page_does_not_fail_the_job(self):
        from services.document_service import DocumentService
        from services.extractors.ocr_extractor import (
            DegenerateOcrError,
            degenerate_ocr_placeholder,
        )

        created_instances = []
        page_store = []
        unified_saves = []

        class FakeOcrExtractor:
            def __init__(self, client, file_path):
                self.client = client
                self.file_path = file_path
                self.page_result = None
                self.recovered = False
                created_instances.append(self)

            async def extract_page(self, page_number, **_kwargs):
                if page_number == 2:
                    raise DegenerateOcrError("Degenerate OCR output detected (repetition loop)")
                result = MagicMock()
                result.page_number = page_number
                result.markdown = f"page{page_number}"
                result.layout_elements = []
                self.page_result = result
                return []

        mock_session = MagicMock()
        mock_doc = MagicMock()
        mock_doc.source_language = "en"
        mock_doc.quality_report = None

        def query_side_effect(*args):
            q = MagicMock()
            if len(args) == 2:
                q.filter.return_value.order_by.return_value.all.return_value = sorted(page_store)
            else:
                model = args[0] if args else None
                if model is FakeDigitizedText:
                    q.filter.return_value.order_by.return_value.first.return_value = None
                    q.filter.return_value.first.return_value = None
                else:
                    q.filter.return_value.first.return_value = mock_doc
                    q.filter.return_value.all.return_value = []
                    q.filter.return_value.order_by.return_value.all.return_value = []
            return q

        mock_session.query.side_effect = query_side_effect
        mock_db_manager = MagicMock()
        mock_db_manager.session.side_effect = lambda: _session_cm(mock_session)

        captured = {}

        class FakeDigitizedText:
            document_id = MagicMock()
            created_at = MagicMock()

            def __init__(self, **kwargs):
                for key, value in kwargs.items():
                    setattr(self, key, value)

            def __setattr__(self, key, value):
                captured[key] = value
                object.__setattr__(self, key, value)

        with (
            patch(
                "services.extractors.docling_pdf_extractor.DoclingPdfExtractor"
            ) as MockPdfExtractor,
            patch(
                "services.extractors.docling_pdf_extractor.classify_pages",
                return_value={1: "scanned", 2: "scanned", 3: "scanned"},
            ),
            patch("services.extractors.ocr_extractor.OcrExtractor", FakeOcrExtractor),
            patch("services.storage_service.DocumentStorageService") as MockStorage,
            patch("openai.AsyncOpenAI"),
            patch("services.document_service.DigitizedText", FakeDigitizedText),
            patch("services.task_manager.task_manager.submit", return_value="TASK_X"),
            patch("services.stage_dispatch.submit_stage", new_callable=AsyncMock),
            patch(
                "services.export_service.export_service.cache_ocr_exports_after_extract",
                new_callable=AsyncMock,
            ),
            patch("data.repositories.DocumentRepository") as MockRepo,
        ):
            MockPdfExtractor.return_value._doc = MagicMock()
            MockRepo.return_value.count_elements.return_value = 0
            MockStorage.return_value.save_page_result = MagicMock(
                side_effect=lambda document_id, page_result, page_type: page_store.append(
                    (page_result.page_number, page_result.markdown)
                )
            )

            def _save_unified(**kwargs):
                unified_saves.append(kwargs)
                page_store.append((kwargs["page_number"], kwargs["markdown_content"]))

            MockStorage.return_value.save_unified_elements = MagicMock(
                side_effect=lambda **kwargs: _save_unified(**kwargs)
            )

            svc = DocumentService()
            result = await svc._run_extraction_body(
                "DOC_TEST",
                file_path="/tmp/fake.pdf",
                fmt="pdf",
                total_pages=3,
                task_id=None,
                db_manager=mock_db_manager,
            )

        assert result["has_ocr_failures"] is True
        assert result["failed_ocr_pages"] == [2]
        assert result["pages_processed"] == 3
        assert len(created_instances) == 3
        assert unified_saves[0]["page_number"] == 2
        assert unified_saves[0]["page_type"] == "ocr_failed"
        assert unified_saves[0]["markdown_content"] == degenerate_ocr_placeholder(2)

        ocr_content = captured.get("ocr_content") or ""
        assert "page1" in ocr_content
        assert "page3" in ocr_content
        assert degenerate_ocr_placeholder(2) in ocr_content


class TestExtractionProgressLeavesRoomForPostProcessing:
    @pytest.mark.asyncio
    async def test_last_page_is_not_100_percent_and_normalizing_is_announced(self):
        """E2E U2: OCR sat at "100 % — Trang N/N" for minutes while the text was
        normalized and exported, with nothing saying the job was still busy."""
        from services.document_service import DocumentService

        class FakeOcrExtractor:
            def __init__(self, client, file_path):
                self.page_result = None
                self.recovered = False

            async def extract_page(self, page_number, **_kwargs):
                result = MagicMock()
                result.page_number = page_number
                result.markdown = f"page{page_number}"
                result.layout_elements = []
                self.page_result = result
                return []

        page_store = []
        mock_session = MagicMock()
        mock_doc = MagicMock(source_language="en", quality_report=None)

        def query_side_effect(*args):
            q = MagicMock()
            if len(args) == 2:
                q.filter.return_value.order_by.return_value.all.return_value = sorted(page_store)
            else:
                q.filter.return_value.first.return_value = mock_doc
                q.filter.return_value.all.return_value = []
                q.filter.return_value.order_by.return_value.all.return_value = []
                q.filter.return_value.order_by.return_value.first.return_value = None
            return q

        mock_session.query.side_effect = query_side_effect
        mock_db_manager = MagicMock()
        mock_db_manager.session.side_effect = lambda: _session_cm(mock_session)
        progress_calls = []

        with (
            patch("services.extractors.docling_pdf_extractor.DoclingPdfExtractor") as MockPdf,
            patch(
                "services.extractors.docling_pdf_extractor.classify_pages",
                return_value={1: "scanned", 2: "scanned"},
            ),
            patch("services.extractors.ocr_extractor.OcrExtractor", FakeOcrExtractor),
            patch("services.storage_service.DocumentStorageService") as MockStorage,
            patch("openai.AsyncOpenAI"),
            patch("services.document_service.DigitizedText", MagicMock()),
            patch("services.task_manager.task_manager.submit", return_value="TASK_X"),
            patch("services.stage_dispatch.submit_stage", new_callable=AsyncMock),
            patch(
                "services.export_service.export_service.cache_ocr_exports_after_extract",
                new_callable=AsyncMock,
            ),
            patch("data.repositories.DocumentRepository") as MockRepo,
            patch(
                "services.document_service.TaskManager.update_progress",
                side_effect=lambda db, task_id, pct, msg, meta=None, **_k: progress_calls.append(
                    (pct, msg)
                ),
            ),
        ):
            MockPdf.return_value._doc = MagicMock()
            MockRepo.return_value.count_elements.return_value = 0
            MockStorage.return_value.save_page_result = MagicMock(
                side_effect=lambda document_id, page_result, page_type: page_store.append(
                    (page_result.page_number, page_result.markdown)
                )
            )
            await DocumentService()._run_extraction_body(
                "DOC_TEST",
                file_path="/tmp/fake.pdf",
                fmt="pdf",
                total_pages=2,
                task_id="EXTRACT_1",
                db_manager=mock_db_manager,
            )

        page_calls = [pct for pct, msg in progress_calls if msg.startswith("Trang ")]
        assert page_calls and max(page_calls) < 100
        messages = [msg for _pct, msg in progress_calls]
        assert any(msg.startswith("Đang chuẩn hóa") for msg in messages)


class TestCleanReExtractionClearsOcrFailures:
    """Live regression (DOC_011, DOC_013): pages that failed on the first run
    were recovered by a re-extraction, yet the digest still warned "8 trang OCR
    không đọc được: 109, 110, …" — an empty failure list returned early and the
    stale report survived."""

    def _doc(self):
        doc = MagicMock()
        doc.quality_report = {
            "ocr_failures": {"pages": [109, 294], "count": 2},
            "warnings": ["2 trang OCR không đọc được (vòng lặp token): 109, 294", "other"],
        }
        return doc

    def _session(self, doc):
        session = MagicMock()
        session.query.return_value.filter.return_value.first.return_value = doc
        return session

    def test_no_failures_clears_the_stale_report(self):
        from services.document_service import _record_ocr_failures

        doc = self._doc()
        _record_ocr_failures(self._session(doc), "DOC_011", [])

        assert "ocr_failures" not in doc.quality_report
        assert doc.quality_report["warnings"] == ["other"]

    def test_failures_still_replace_the_report(self):
        from services.document_service import _record_ocr_failures

        doc = self._doc()
        _record_ocr_failures(self._session(doc), "DOC_011", [7])

        assert doc.quality_report["ocr_failures"] == {"pages": [7], "count": 1}
        assert doc.quality_report["warnings"][0] == "other"
        assert "7" in doc.quality_report["warnings"][1]


class TestScannedPagesOverlapTheTextPhase:
    """A hybrid PDF used to finish every Docling text window (CPU) before its
    first scanned page reached vLLM (GPU), so each resource idled while the
    other worked: 13 s of a 64 s run on a 60-page DOC_008 slice."""

    async def _run_hybrid(self, text_phase, ocr_extract):
        from services.document_service import DocumentService

        class FakeOcrExtractor:
            def __init__(self, client, file_path):
                self.page_result = None
                self.recovered = False

            async def extract_page(self, page_number, **_kwargs):
                await ocr_extract(page_number)
                result = MagicMock()
                result.page_number = page_number
                result.markdown = f"page{page_number}"
                result.layout_elements = []
                self.page_result = result
                return []

        page_store = []
        mock_session = MagicMock()
        mock_doc = MagicMock(source_language="en", quality_report=None)

        def query_side_effect(*args):
            q = MagicMock()
            if len(args) == 2:
                q.filter.return_value.order_by.return_value.all.return_value = sorted(page_store)
            else:
                q.filter.return_value.first.return_value = mock_doc
                q.filter.return_value.all.return_value = []
                q.filter.return_value.order_by.return_value.all.return_value = []
                q.filter.return_value.order_by.return_value.first.return_value = None
            return q

        mock_session.query.side_effect = query_side_effect
        mock_db_manager = MagicMock()
        mock_db_manager.session.side_effect = lambda: _session_cm(mock_session)

        async def fake_text_phase(self, *, pages, save_page, on_page_done, **_kw):
            await text_phase()
            for page in pages:
                page_store.append((page, f"page{page}"))
                on_page_done()

        with (
            patch("services.extractors.docling_pdf_extractor.DoclingPdfExtractor") as MockPdf,
            patch(
                "services.extractors.docling_pdf_extractor.classify_pages",
                return_value={1: "text", 2: "scanned", 3: "text"},
            ),
            patch("services.extractors.ocr_extractor.OcrExtractor", FakeOcrExtractor),
            patch("services.document_service.DocumentService._extract_text_pages", fake_text_phase),
            patch("services.extractors.docling_layout_extractor.DoclingLayoutExtractor"),
            patch("services.storage_service.DocumentStorageService") as MockStorage,
            patch("openai.AsyncOpenAI"),
            patch("services.document_service.DigitizedText", MagicMock()),
            patch("services.stage_dispatch.submit_stage", new_callable=AsyncMock),
            patch("data.repositories.DocumentRepository") as MockRepo,
        ):
            MockPdf.return_value._doc = MagicMock()
            MockRepo.return_value.count_elements.return_value = 0
            MockStorage.return_value.save_page_result = MagicMock(
                side_effect=lambda document_id, page_result, page_type: page_store.append(
                    (page_result.page_number, page_result.markdown)
                )
            )
            return await DocumentService()._run_extraction_body(
                "DOC_TEST",
                file_path="/tmp/fake.pdf",
                fmt="pdf",
                total_pages=3,
                task_id=None,
                db_manager=mock_db_manager,
            )

    @pytest.mark.asyncio
    async def test_scanned_ocr_runs_while_docling_converts(self):
        ocr_started = asyncio.Event()

        async def text_phase():
            await asyncio.wait_for(ocr_started.wait(), timeout=1.0)

        async def ocr_extract(page_number):
            ocr_started.set()

        result = await self._run_hybrid(text_phase, ocr_extract)

        assert result["pages_processed"] == 3

    @pytest.mark.asyncio
    async def test_a_failing_phase_cancels_the_other_and_keeps_its_error(self):
        """Temporal must see the original exception (its type drives retry vs
        non-retryable), and the sibling must not keep writing pages."""
        text_cancelled = asyncio.Event()

        async def text_phase():
            try:
                await asyncio.sleep(5)
            except asyncio.CancelledError:
                text_cancelled.set()
                raise

        async def ocr_extract(page_number):
            raise RuntimeError("vLLM down")

        with pytest.raises(RuntimeError, match="vLLM down"):
            await self._run_hybrid(text_phase, ocr_extract)

        assert text_cancelled.is_set()
