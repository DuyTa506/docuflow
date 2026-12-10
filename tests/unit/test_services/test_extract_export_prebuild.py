"""The OCR export prebuild runs after EXTRACT, not inside it.

Building the four OCR downloads of a large book took up to 25 min inside the
extraction: the EXTRACT task stayed RUNNING and its per-user slot taken, so
during batches the LLM sat idle for 25–30 min. Extraction now returns as soon as
the text is stored (Temporal finalize / task_manager mark it COMPLETED and free
the slot); the prebuild runs as a best-effort background step with no task row.
"""

import asyncio
from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from services import document_service as ds
from services.document_service import DocumentService
from services.export_service import ExportService

RESULT = {"pages_processed": 3, "element_count": 0, "failed_ocr_pages": []}


async def _drain():
    while ds._export_prebuilds:
        await asyncio.gather(*list(ds._export_prebuilds))


@contextmanager
def _fresh_extraction(cache):
    """`_run_extraction` on a new PDF with the body and the export build stubbed."""
    doc = MagicMock(processing_status="INIT", file_path="documents/D/f.pdf", format="pdf")
    doc.total_pages = 3
    session = MagicMock()
    session.query.return_value.filter.return_value.first.return_value = doc
    cm = MagicMock()
    cm.__enter__ = MagicMock(return_value=session)
    cm.__exit__ = MagicMock(return_value=False)
    dbm = MagicMock()
    dbm.session.return_value = cm
    with (
        patch("services.document_service.get_db_manager", return_value=dbm),
        patch("data.repositories.DocumentRepository"),
        patch("services.export_service.export_service.invalidate_ocr_exports"),
        patch("services.export_service.export_service.cache_ocr_exports_after_extract", cache),
        patch("services.object_storage.get_object_storage") as storage,
        patch("services.document_service.TaskManager.update_progress") as progress,
        patch.object(
            DocumentService, "_run_extraction_body", new_callable=AsyncMock, return_value=RESULT
        ),
    ):
        storage.return_value.resolve_local_or_key.return_value = "documents/D/f.pdf"
        yield progress


class TestExtractionDoesNotWaitForExports:
    async def test_extraction_returns_while_the_prebuild_is_still_running(self):
        started, release = asyncio.Event(), asyncio.Event()

        async def _slow_build(_db, _doc_id):
            started.set()
            await release.wait()

        with _fresh_extraction(AsyncMock(side_effect=_slow_build)) as progress:
            result = await asyncio.wait_for(
                DocumentService()._run_extraction("DOC_P1", task_id="EXTRACT_1"), 1
            )
            await asyncio.wait_for(started.wait(), 1)
            assert result == RESULT
            assert ds._export_prebuilds  # still building, outside the task
            release.set()
            await _drain()

        # Progress belongs to the EXTRACT task, which is finished by now.
        assert all(c.args[2] != 98 for c in progress.call_args_list)

    async def test_a_failed_prebuild_is_logged_not_raised(self, caplog):
        with _fresh_extraction(AsyncMock(side_effect=RuntimeError("pandoc missing"))):
            result = await DocumentService()._run_extraction("DOC_P2", task_id="EXTRACT_2")
            await _drain()
        assert result == RESULT
        assert "DOC_P2" in caplog.text

    async def test_prebuilds_run_one_document_at_a_time(self):
        running, peak = 0, 0

        async def _build(_db, _doc_id):
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.01)
            running -= 1

        with _fresh_extraction(AsyncMock(side_effect=_build)):
            for n in range(3):
                ds.schedule_ocr_export_prebuild(f"DOC_Q{n}")
            await _drain()
        assert peak == 1


class TestNormalizedPdfOnlyWhenTextWasOverridden:
    async def _prebuilt(self, *, text_overridden: bool) -> list[tuple]:
        svc = ExportService.__new__(ExportService)
        svc.storage = MagicMock()
        calls = []

        def _build(_session, _doc, **kw):
            calls.append((kw["content_type"], kw["fmt"]))
            return ("k", "n", "m", None)

        svc.get_or_build_ocr_export = MagicMock(side_effect=_build)
        with (
            patch("services.export_service.DocumentRepository") as repo,
            patch("services.export_service.get_db_manager"),
            patch("services.export_service.is_native_word_document", return_value=False),
        ):
            repo.return_value.get.return_value = MagicMock(id="DOC_1", format="pdf")
            repo.return_value.get_digitized_text.return_value = MagicMock(
                text_overridden=text_overridden
            )
            await svc.cache_ocr_exports_after_extract(MagicMock(), "DOC_1")
        return calls

    async def test_fresh_ocr_skips_the_normalized_pdf(self):
        calls = await self._prebuilt(text_overridden=False)
        assert ("normalized", "pdf") not in calls
        assert set(calls) == {("ocr", "docx"), ("ocr", "pdf"), ("normalized", "docx")}

    async def test_uploaded_text_still_gets_its_pdf(self):
        calls = await self._prebuilt(text_overridden=True)
        assert ("normalized", "pdf") in calls
