"""Terms drifted between units: "non-maskable interrupt" became two different
Vietnamese phrases a few paragraphs apart (E2E Q5). The document's bilingual
keywords give a small glossary that every translation unit now sees."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from core.pageindex.enrichment.translator import StructuredTranslator
from utils.glossary import glossary_clause, parse_glossary

DISPLAYS = [
    "Hiệu ứng hạt đơn (单粒子效应)",
    "Ngắt không che được (Non-maskable interrupt)",
    "no parentheses here",
    None,
]


def test_parse_bilingual_display():
    assert parse_glossary(DISPLAYS) == {
        "单粒子效应": "Hiệu ứng hạt đơn",
        "Non-maskable interrupt": "Ngắt không che được",
    }


def test_clause_lists_only_terms_present_in_the_text():
    glossary = parse_glossary(DISPLAYS)
    clause = glossary_clause(glossary, "The NON-MASKABLE INTERRUPT line is sampled.")
    assert "Non-maskable interrupt → ngắt không che được" in clause
    assert "单粒子效应" not in clause
    assert glossary_clause(glossary, "nothing relevant") == ""


@pytest.mark.asyncio
async def test_translation_prompt_carries_the_glossary():
    llm = MagicMock()
    llm.chat_completion_with_finish_reason = AsyncMock(return_value=("Đường ngắt", "stop"))
    t = StructuredTranslator(llm_client=llm, source_lang="en", target_lang="vi")
    t.count_tokens = MagicMock(return_value=10)
    t.glossary = parse_glossary(DISPLAYS)

    await t._translate_text_impl("The non-maskable interrupt line.")

    prompt = llm.chat_completion_with_finish_reason.await_args[0][0]
    assert "ngắt không che được" in prompt


class TestTermsInsideASentence:
    """Termbase terms are stored capitalised ("Bán dẫn công suất"); pasted into a title
    they read as English Title Case: "Cẩm nang ứng dụng Bán dẫn công suất"."""

    def test_a_common_term_is_given_lowercase_to_the_prompt(self):
        from utils.glossary import sentence_case_term

        assert sentence_case_term("Power Semiconductors", "Bán dẫn công suất") == (
            "bán dẫn công suất"
        )
        assert sentence_case_term("Flyback converter", "Mạch Flyback") == "mạch Flyback"

    def test_names_and_acronyms_keep_their_capitals(self):
        from utils.glossary import sentence_case_term

        assert sentence_case_term("MOSFET", "MOSFET công suất") == "MOSFET công suất"
        assert sentence_case_term("Fourier transform", "Fourier") == "Fourier"
        assert sentence_case_term("Ministry of Education", "Bộ Giáo dục") == "Bộ Giáo dục"

    def test_the_prompt_shows_the_sentence_form(self):
        clause = glossary_clause({"Power Electronics": "Điện tử công suất"}, "power electronics")

        assert "→ điện tử công suất" in clause

    def test_a_term_capitalised_mid_title_is_lowered(self):
        from utils.glossary import settle_terms

        glossary = {
            "Power Semiconductors": "Bán dẫn công suất",
            "Resonant converter": "Bộ biến đổi cộng hưởng",
            "Power Electronics": "Điện tử công suất",
        }
        assert settle_terms("Cẩm nang ứng dụng Bán dẫn công suất", glossary) == (
            "Cẩm nang ứng dụng bán dẫn công suất"
        )
        assert settle_terms("Thiết kế Bộ biến đổi Cộng hưởng tần số cao", glossary) == (
            "Thiết kế bộ biến đổi cộng hưởng tần số cao"
        )
        # the start of a title or sentence, and an all-caps cover line, stay as written
        assert settle_terms("Điện tử công suất. Bán dẫn công suất", glossary) == (
            "Điện tử công suất. Bán dẫn công suất"
        )
        assert settle_terms("GIÁO TRÌNH ĐIỆN TỬ CÔNG SUẤT", glossary) == (
            "GIÁO TRÌNH ĐIỆN TỬ CÔNG SUẤT"
        )

    def test_a_numbered_heading_keeps_its_capital(self):
        """Live: a contents line «3.10 Bộ băm xung lý tưởng ..... 77» became «3.10 bộ băm
        xung lý tưởng»; a section number opens a heading, it is not mid-sentence."""
        from utils.glossary import settle_terms

        glossary = {"Chopper": "Bộ băm xung"}
        assert settle_terms("..... 77 3.10 Bộ băm xung lý tưởng ..... 77", glossary) == (
            "..... 77 3.10 Bộ băm xung lý tưởng ..... 77"
        )
        assert settle_terms("Hình 3.2: Bộ băm xung", glossary) == "Hình 3.2: Bộ băm xung"
        assert settle_terms("Dùng một Bộ băm xung", glossary) == "Dùng một bộ băm xung"
