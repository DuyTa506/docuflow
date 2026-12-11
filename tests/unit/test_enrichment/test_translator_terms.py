"""A unit whose translation misses a termbase term gets one targeted repair.

Measured on 11 books, 15% of term occurrences were rendered outside the accepted
renderings («chu kỳ nhiệm vụ» for duty cycle, «trình điều khiển cổng» for gate driver)
although the glossary was in the prompt. Translate-then-check-then-repair (WMT 2023
terminology task) fixes only those units.
"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from core.pageindex.enrichment.translator import StructuredTranslator

FORMS = {"duty cycle": ["hệ số lấp đầy", "tỉ số chu kỳ"], "gate driver": ["mạch lái cổng"]}


class _Cache:
    def __init__(self, hits=None):
        self.store = dict(hits or {})

    def get(self, kind, text):
        return self.store.get((kind, text))

    def put(self, kind, text, translated):
        self.store[(kind, text)] = translated


def _translator(*answers):
    llm = MagicMock()
    llm.count_tokens = MagicMock(return_value=10)
    llm.chat_completion_with_finish_reason = AsyncMock(side_effect=[(a, "stop") for a in answers])
    t = StructuredTranslator(llm, source_lang="en", target_lang="vi")
    t.term_forms = dict(FORMS)
    return t, llm


@pytest.mark.asyncio
async def test_a_missed_term_is_repaired_and_the_repair_is_cached():
    t, llm = _translator("Chu kỳ nhiệm vụ của mạch là 0,5.", "Hệ số lấp đầy của mạch là 0,5.")
    t.unit_cache = _Cache()

    out = await t.translate_text("The duty cycle of the circuit is 0.5.")

    assert out == "Hệ số lấp đầy của mạch là 0,5."
    repair_prompt = llm.chat_completion_with_finish_reason.call_args_list[1].args[0]
    assert "duty cycle → hệ số lấp đầy" in repair_prompt
    assert t.unit_cache.store[("text", "The duty cycle of the circuit is 0.5.")] == out
    assert t.term_repairs == 1


@pytest.mark.asyncio
async def test_an_accepted_alternative_needs_no_repair():
    t, llm = _translator("Tỉ số chu kỳ của mạch là 0,5.")

    out = await t.translate_text("The duty cycle of the circuit is 0.5.")

    assert out == "Tỉ số chu kỳ của mạch là 0,5."
    assert llm.chat_completion_with_finish_reason.call_count == 1


@pytest.mark.asyncio
async def test_a_cached_unit_is_checked_too():
    source = "The gate driver of the MOSFET."
    t, llm = _translator("Mạch lái cổng của MOSFET.")
    t.unit_cache = _Cache({("text", source): "Trình điều khiển cổng của MOSFET."})

    out = await t.translate_text(source)

    assert out == "Mạch lái cổng của MOSFET."
    assert t.unit_cache.store[("text", source)] == out


@pytest.mark.asyncio
async def test_a_repair_that_rewrites_the_unit_or_fixes_nothing_is_rejected():
    source = "The duty cycle of the circuit is 0.5 at full load."
    first = "Chu kỳ nhiệm vụ của mạch là 0,5 khi đầy tải."
    t, _ = _translator(first, "Hệ số lấp đầy.")  # too short: not the same sentence
    assert await t.translate_text(source) == first

    t, _ = _translator(first, "Chu kỳ nhiệm vụ của mạch bằng 0,5 khi đầy tải.")
    assert await t.translate_text(source) == first


@pytest.mark.asyncio
async def test_an_untranslated_unit_is_not_repaired():
    english = "The duty cycle of the circuit is 0.5."
    t, llm = _translator(english, english, english)  # first try + two stricter retries

    await t.translate_text(english)

    prompts = [c.args[0] for c in llm.chat_completion_with_finish_reason.call_args_list]
    assert len(prompts) == 3
    assert not any("Correct the terminology" in p for p in prompts)
