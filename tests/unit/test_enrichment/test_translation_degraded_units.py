"""A unit that falls back to its source text is counted, sampled, logged with the
run's ids and stored on the Translation, instead of vanishing into a log line."""

import logging
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.pageindex.enrichment.translator import StructuredTranslator


def _failing_llm():
    """Every completion is empty, so every unit degrades after its retries."""
    llm = AsyncMock()
    llm.chat_completion_with_finish_reason = AsyncMock(return_value=("", "stop"))
    llm.count_tokens = MagicMock(return_value=100)
    return llm


def _translator(llm):
    t = StructuredTranslator(llm_client=llm, source_lang="en", target_lang="vi", chunk_size=6000)
    t.document_id = "DOC_042"
    t.translation_id = "tr-abc"
    return t


@pytest.mark.asyncio
async def test_degraded_log_line_names_the_document_and_translation(caplog):
    translator = _translator(_failing_llm())

    with caplog.at_level(logging.WARNING, logger="core.pageindex.enrichment.translator"):
        await translator.translate_text("A meaningful source paragraph.")

    line = next(r.getMessage() for r in caplog.records if "degraded" in r.getMessage())
    assert "DOC_042" in line
    assert "tr-abc" in line


@pytest.mark.asyncio
async def test_report_counts_every_unit_but_keeps_at_most_20_samples():
    translator = _translator(_failing_llm())

    for i in range(25):
        await translator.translate_text(f"Distinct source paragraph number {i}.")

    report = translator.degraded_report()
    assert report["count"] == 25
    assert len(report["samples"]) == 20
    assert report["samples"][0]["text"] == "Distinct source paragraph number 0."
    assert report["samples"][0]["reason"]


@pytest.mark.asyncio
async def test_a_long_unit_is_sampled_truncated():
    translator = _translator(_failing_llm())

    await translator.translate_text("Long source sentence. " * 40)

    assert len(translator.degraded_report()["samples"][0]["text"]) <= 200


@pytest.mark.asyncio
async def test_a_degraded_title_is_reported_too():
    translator = _translator(_failing_llm())

    await translator.translate_title("Chapter One: Introduction to the subject")

    assert translator.degraded_report()["count"] == 1


def test_a_clean_run_reports_nothing():
    assert _translator(_failing_llm()).degraded_report() is None


@pytest.mark.asyncio
async def test_run_translation_stores_the_report_on_the_translation_row():
    from data.database import get_db_manager
    from data.db_models import DigitizedText, Document, Translation
    from services.translation_service import TranslationService

    with get_db_manager().session() as db:
        db.add(Document(id="DOC_DGR1", title="t", format="pdf", processing_status="EXTRACTED"))
        db.add(DigitizedText(id="DT_DGR1", document_id="DOC_DGR1", normalized_content="Text."))
        db.add(Translation(id="tr-dgr1", document_id="DOC_DGR1", target_language="vi"))

    seen = {}

    async def fake_route(self, document_id, flat_text, translator, **_kw):
        seen["ids"] = (translator.document_id, translator.translation_id)
        await translator.translate_text("A paragraph the model will not translate.")
        return {"translated_content": "x", "translation_mode": "flat"}

    with (
        patch("api.dependencies.get_llm_client", return_value=_failing_llm()),
        patch("services.object_storage.get_object_storage", return_value=MagicMock()),
        patch("services.translation_service.overlay_rollback_enabled", return_value=False),
        patch.object(TranslationService, "_translate_pdf_elements_or_flat", fake_route),
    ):
        result, _ = await TranslationService()._run_translation(
            "DOC_DGR1", "vi", translation_id="tr-dgr1"
        )

    assert seen["ids"] == ("DOC_DGR1", "tr-dgr1")
    assert result["degraded_units"] == 1
    with get_db_manager().session() as db:
        stored = db.get(Translation, "tr-dgr1").degraded_units
    assert stored["count"] == 1
    assert stored["samples"][0]["text"] == "A paragraph the model will not translate."
