"""A unit whose output is unusable (left in the source language, degenerate) gets
a bounded retry with a stricter prompt before it falls back to the source text."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from core.pageindex.enrichment.translator import StructuredTranslator, left_in_source_language

SOURCE = "The switching losses grow with the frequency of the converter."
GOOD = "Tổn hao chuyển mạch tăng theo tần số của bộ biến đổi."


def _llm(*outputs):
    llm = AsyncMock()
    llm.chat_completion_with_finish_reason = AsyncMock(side_effect=[(o, "stop") for o in outputs])
    llm.count_tokens = MagicMock(return_value=100)
    return llm


def _translator(llm):
    return StructuredTranslator(llm_client=llm, source_lang="en", target_lang="vi")


@pytest.mark.asyncio
async def test_source_language_output_then_good_output_is_translated_not_degraded():
    llm = _llm(SOURCE, GOOD)
    translator = _translator(llm)

    out = await translator.translate_text(SOURCE)

    assert out == GOOD
    assert translator.degraded_units == 0
    assert llm.chat_completion_with_finish_reason.await_count == 2


@pytest.mark.asyncio
async def test_long_wrong_language_output_then_good_output_is_translated():
    source = " ".join(f"Sentence {i} explains how the converter behaves." for i in range(8))
    good = " ".join(f"Câu {i} giải thích cách bộ biến đổi hoạt động." for i in range(8))
    french = " ".join(f"La phrase {i} explique le comportement du convertisseur." for i in range(8))
    llm = _llm(french, good)
    translator = _translator(llm)

    with patch(
        "core.pageindex.enrichment.validation.detect_source_language", side_effect=["fr", "vi"]
    ):
        out = await translator.translate_text(source)

    assert out == good
    assert translator.degraded_units == 0


@pytest.mark.asyncio
async def test_three_bad_outputs_degrade_the_unit():
    llm = _llm(SOURCE, SOURCE, SOURCE)
    translator = _translator(llm)

    out = await translator.translate_text(SOURCE)

    assert out == SOURCE
    assert translator.degraded_units == 1
    assert translator.degraded_report()["samples"][0]["reason"] == "untranslated"
    assert llm.chat_completion_with_finish_reason.await_count == 3


@pytest.mark.asyncio
async def test_the_retry_prompt_is_stricter_and_cooler():
    llm = _llm(SOURCE, GOOD)
    translator = _translator(llm)

    await translator.translate_text(SOURCE)

    first, second = llm.chat_completion_with_finish_reason.await_args_list
    first_prompt, second_prompt = first.args[0], second.args[0]
    for section in ("ROLE:", "TASK:", "CONSTRAINTS:", "OUTPUT FORMAT:"):
        assert section in second_prompt
    assert second_prompt.index("ROLE:") < second_prompt.index("TASK:")
    assert second_prompt.index("CONSTRAINTS:") < second_prompt.index("OUTPUT FORMAT:")
    assert "Vietnamese only" in second_prompt
    assert "verbatim" in second_prompt
    assert "not in Vietnamese" in second_prompt  # says why the first answer failed
    assert SOURCE in second_prompt
    assert "ROLE:" not in first_prompt
    assert second.kwargs["temperature"] < 0.5
    assert "temperature" not in first.kwargs


@pytest.mark.asyncio
async def test_a_title_left_in_english_is_retried():
    title = "Thermal behaviour of the power module"
    llm = _llm(title, "Đặc tính nhiệt của mô-đun công suất")
    translator = _translator(llm)

    out = await translator.translate_title(title)

    assert out == "Đặc tính nhiệt của mô-đun công suất"
    assert translator.degraded_units == 0


@pytest.mark.asyncio
async def test_a_reference_kept_verbatim_is_not_retried():
    ref = "[3] T.A. Lipo, Vector control of AC machines, Oxford University Press, 1996."
    llm = _llm(ref)
    translator = _translator(llm)

    out = await translator.translate_text(ref)

    assert out == ref
    assert translator.degraded_units == 0
    assert llm.chat_completion_with_finish_reason.await_count == 1


@pytest.mark.asyncio
async def test_an_llm_error_then_good_output_is_translated():
    llm = AsyncMock()
    llm.chat_completion_with_finish_reason = AsyncMock(
        side_effect=[RuntimeError("boom"), (GOOD, "stop")]
    )
    llm.count_tokens = MagicMock(return_value=100)
    translator = _translator(llm)

    assert await translator.translate_text(SOURCE) == GOOD
    assert translator.degraded_units == 0


class TestLeftInSourceLanguage:
    @pytest.mark.parametrize(
        "text",
        [
            SOURCE,
            "Min. Secondary Inductor Voltage: \\( V_{N_{s},min} \\)",
            "Fig. 4.13 Réponse de la vitesse estimée par la commande",
            "Силовые полупроводниковые ключи и их применение в электроприводе",
            "3 Types of ADC and DAC",
            "Diode Schottky Silicon Carbide (SiC)",
        ],
    )
    def test_prose_still_in_the_source_language(self, text):
        assert left_in_source_language(text)

    @pytest.mark.parametrize(
        "text",
        [
            GOOD,
            "Hình 2.1: Tính toán Loss.",  # accents Vietnamese shares with French
            "- Các chân vào/ra logic GPIO.",
            "[12] Sen, P.C. Thyristor DC Drives, John Wiley, 1981.",
            "25. Khalil, H.K. Nonlinear Systems; Prentice-Hall: Upper Saddle River, NJ, USA, 1996.",
            "I ripple = 1 L 1 · ( 1 2 · V in · n s n p - V f - V out )",
            "SEMiX50 DUT PWM",
            "M. Sc. Andreas Gießmann / Dr.-Ing. Sven Berberich",
            "Paul Scherrer Institute, Villigen, Switzerland",
            "Jordi Burriel-Valencia, Ruben Puche-Panadero, Javier Martinez-Roman and Juan Perez",
            "http://www.arrow.com\nArrow Electronics\nhttp://www.avnet.com\nAvnet Electronics",
            "CIGRE. Thermal Behavior of Overhead Conductors. Electra 1992 , 144 , 107-125.",
            "Contact: john.smith@example.com or visit https://example.com/power/electronics",
            "Introduction to converters ........ 12\nSwitching devices ....... 15\n"
            "Thermal design of modules ...... 18\nMagnetic components here ..... 21\n"
            "Control of converters ....... 25\nApplications in drives ...... 30",
        ],
    )
    def test_not_flagged(self, text):
        assert not left_in_source_language(text)
