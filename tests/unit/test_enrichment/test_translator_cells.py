"""Table cells are translated in marked batches, not one LLM call per cell."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from core.pageindex.enrichment.translator import StructuredTranslator


def _translator(answer):
    llm = MagicMock()
    llm.chat_completion = AsyncMock(return_value=answer)
    t = StructuredTranslator(llm_client=llm, source_lang="en", target_lang="vi")
    t.count_tokens = MagicMock(return_value=10)
    return t, llm


@pytest.mark.asyncio
async def test_batch_answer_is_mapped_by_marker_not_by_line_order():
    t, llm = _translator("⟦2⟧ Điện áp\n⟦1⟧ Tên")

    out = await t.translate_cells(["Name", "Voltage", "Name"])

    assert out == ["Tên", "Điện áp", "Tên"]
    assert llm.chat_completion.await_count == 1
    assert "⟦3⟧" not in llm.chat_completion.await_args[0][0]  # duplicates sent once


@pytest.mark.asyncio
async def test_missing_marker_falls_back_to_single_title_translation():
    t, _ = _translator("⟦1⟧ Tên")
    t.translate_title = AsyncMock(return_value="Điện áp")

    out = await t.translate_cells(["Name", "Voltage"])

    assert out == ["Tên", "Điện áp"]
    t.translate_title.assert_awaited_once_with("Voltage")


@pytest.mark.asyncio
async def test_same_language_is_a_no_op():
    llm = MagicMock()
    llm.chat_completion = AsyncMock()
    t = StructuredTranslator(llm_client=llm, source_lang="vi", target_lang="vi")

    assert await t.translate_cells(["Tên"]) == ["Tên"]
    llm.chat_completion.assert_not_awaited()


@pytest.mark.asyncio
async def test_figure_labels_get_their_own_prompt_and_cache():
    """With the table-cell prompt ("keep symbols and code unchanged") the model
    returned "Start", "Diode" and glued OCR words ("Faulttolerantcontrolenabled")
    as they were, so a third of the worded figures kept English labels."""
    t, llm = _translator("⟦1⟧ Bắt đầu")
    t.unit_cache = MagicMock()
    t.unit_cache.get.return_value = None

    out = await t.translate_labels(["Start"])

    assert out == ["Bắt đầu"]
    prompt = llm.chat_completion.await_args[0][0]
    assert "figure" in prompt and "dropped the spaces" in prompt
    assert "table cell" not in prompt
    t.unit_cache.put.assert_called_once_with("label", "Start", "Bắt đầu")


@pytest.mark.asyncio
async def test_a_title_answer_does_not_keep_the_prompt_label():
    """The title prompt ends "Translated title:" and the model echoed it: 36 headings
    across seven books printed "Translated title: Bộ biến đổi Zeta"."""
    t, llm = _translator("")
    llm.chat_completion_with_finish_reason = AsyncMock(
        return_value=("Translated title: Bộ biến đổi Zeta", "stop")
    )

    assert await t.translate_title("Zeta Converter") == "Bộ biến đổi Zeta"


@pytest.mark.asyncio
async def test_a_glossary_term_is_not_title_cased_mid_title():
    """ "Design of Resonant Converters…" came back "Thiết kế Bộ biến đổi Cộng hưởng…"."""
    llm = MagicMock()
    llm.count_tokens = MagicMock(return_value=10)
    llm.chat_completion_with_finish_reason = AsyncMock(
        return_value=("Thiết kế Bộ biến đổi Cộng hưởng tần số cao", "stop")
    )
    t = StructuredTranslator(llm, source_lang="en", target_lang="vi")
    t.glossary = {"Resonant Converters": "Bộ biến đổi cộng hưởng"}

    out = await t.translate_title("Design of Resonant Converters at High Frequency")

    assert out == "Thiết kế bộ biến đổi cộng hưởng tần số cao"


def test_the_book_title_joins_the_translation_glossary():
    from utils.domain_profile import translation_glossary

    glossary = translation_glossary(
        [],
        {},
        bibliographic={
            "title_original": "Switch-Mode Power Supply Reference Manual",
            "title_vi": "Sổ tay tra cứu nguồn xung",
        },
    )

    assert glossary["Switch-Mode Power Supply Reference Manual"] == "Sổ tay tra cứu nguồn xung"
