"""Page writes stop once the Document row is gone.

Live regression (Dec 5-6): extraction kept writing pages after DOC_012 was
deleted, and MinIO still holds documents/DOC_038/pages/0001.jpg and
documents/DOC_039/pages/0001.jpg for documents the DB no longer has. The page
save choke points refuse a deleted document before uploading anything, the
activity turns that into a non-retryable failure, and the page loop stops.
"""

import asyncio
import base64
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image
from temporalio.exceptions import ApplicationError

import services.storage_service as storage_mod
from data.db_models import Document
from services.storage_service import DocumentGoneError, DocumentStorageService
from serving.logic import ServicePageResult


def _jpeg_b64() -> str:
    buf = BytesIO()
    Image.new("RGB", (4, 4)).save(buf, format="JPEG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture(autouse=True)
def _fresh_cache():
    storage_mod._doc_confirmed_at.clear()
    yield
    storage_mod._doc_confirmed_at.clear()


def _storage(exists):
    """A storage over a mock session; ``exists`` is a bool or a list of answers in order."""
    session = MagicMock()
    answers = exists if isinstance(exists, list) else None
    probe = session.query.return_value.filter.return_value.scalar
    if answers is None:
        probe.return_value = "DOC" if exists else None
    else:
        probe.side_effect = ["DOC" if a else None for a in answers]
    session.query.return_value.filter.return_value.first.return_value = None
    objects = MagicMock()
    with patch("services.storage_service.get_object_storage", return_value=objects):
        storage = DocumentStorageService(session)
    return storage, session, objects


def _probes(session) -> int:
    return sum(1 for c in session.query.call_args_list if c.args and c.args[0] is Document.id)


def _save_unified(storage, doc_id="DOC_GONE_1", page=1):
    return storage.save_unified_elements(
        document_id=doc_id,
        page_number=page,
        markdown_content="x",
        layout_dicts=[],
        page_type="text",
        page_image_b64=_jpeg_b64(),
    )


class TestChokePointsRefuseADeletedDocument:
    def test_save_page_result_uploads_nothing(self):
        storage, session, objects = _storage(exists=False)
        result = ServicePageResult(page_num=1, markdown="a", image_base64=_jpeg_b64())
        with pytest.raises(DocumentGoneError, match="DOC_GONE_1"):
            storage.save_page_result("DOC_GONE_1", result)
        objects.put_bytes.assert_not_called()
        session.add.assert_not_called()
        session.commit.assert_not_called()

    def test_save_unified_elements_uploads_nothing(self):
        storage, session, objects = _storage(exists=False)
        with pytest.raises(DocumentGoneError, match="DOC_GONE_1"):
            _save_unified(storage)
        objects.put_bytes.assert_not_called()
        session.add.assert_not_called()

    def test_live_document_still_saves(self):
        storage, session, objects = _storage(exists=True)
        _save_unified(storage, doc_id="DOC_LIVE_1")
        objects.put_bytes.assert_called_once()
        session.commit.assert_called_once()


class TestExistenceCheckIsCheap:
    def test_present_is_cached_briefly(self):
        storage, session, _ = _storage(exists=True)
        with patch("services.storage_service.time.monotonic", side_effect=[100.0, 101.0]):
            _save_unified(storage, doc_id="DOC_LIVE_2", page=1)
            _save_unified(storage, doc_id="DOC_LIVE_2", page=2)
        assert _probes(session) == 1

    def test_cache_expires_and_then_sees_the_delete(self):
        storage, session, objects = _storage(exists=[True, False])
        ttl = storage_mod.DOCUMENT_EXISTS_TTL_S
        with patch("services.storage_service.time.monotonic", side_effect=[100.0, 100.0 + ttl]):
            _save_unified(storage, doc_id="DOC_LIVE_3", page=1)
            with pytest.raises(DocumentGoneError):
                _save_unified(storage, doc_id="DOC_LIVE_3", page=2)
        assert _probes(session) == 2
        assert objects.put_bytes.call_count == 1

    def test_gone_is_never_cached(self):
        """Only a fresh DB answer can say "gone"; a later present answer is believed."""
        storage, session, _ = _storage(exists=[False, True])
        with pytest.raises(DocumentGoneError):
            _save_unified(storage, doc_id="DOC_LIVE_4")
        _save_unified(storage, doc_id="DOC_LIVE_4")
        assert _probes(session) == 2


class TestActivityStopsForGood:
    @pytest.mark.asyncio
    async def test_document_gone_is_non_retryable(self):
        from workflows.activities.extraction_activities import (
            ExtractionRunInput,
            run_extraction_activity,
        )

        async def _gone(*_a, **_k):
            raise DocumentGoneError("DOC_GONE_9")

        with (
            patch("workflows.activities.extraction_activities.activity.info") as info,
            patch("services.document_service.DocumentService._run_extraction", new=_gone),
            patch("utils.gpu_memory.release_cached_gpu_memory"),
        ):
            info.return_value.attempt = 1
            with pytest.raises(ApplicationError) as exc:
                await run_extraction_activity(ExtractionRunInput("DOC_GONE_9", "TSK_1"))
        assert exc.value.non_retryable is True
        assert exc.value.type == "DocumentGoneError"


class TestParallelPageLoopStops:
    @pytest.mark.asyncio
    async def test_first_failure_cancels_the_remaining_pages(self):
        """asyncio.gather left the other pages running: a deleted book kept OCRing."""
        from services.translators._parallel import run_parallel

        started = []

        async def worker(_idx, page):
            started.append(page)
            await asyncio.sleep(0.01)
            if page == 1:
                raise DocumentGoneError("DOC_GONE_10")
            await asyncio.sleep(0.01)
            return page

        with pytest.raises(DocumentGoneError):
            await run_parallel(list(range(1, 11)), worker, parallelism=2)
        await asyncio.sleep(0.2)
        # The failing item's freed slot may let one more start before the cancel
        # lands; before the fix all 10 pages ran.
        assert len(started) <= 3
