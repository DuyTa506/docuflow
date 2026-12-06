"""Tạo sao: 13/26 cặp (thuật ngữ, cách viết) của sách Ballistics khớp termbase — «nội đạn học»
cạnh «Đạn đạo trong nòng», «yaw of repose» để nguyên tiếng Anh. Prompt đã chứa termbase
mà model vẫn lệch một nửa số lần, nên có một lượt sửa riêng chỉ đổi cách gọi thuật ngữ."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from services.term_consistency import (
    collapse_term_echo,
    enforce_termbase,
    fix_stray_script,
    safe_revision,
)

GLOSSARY = {"Interior Ballistics": "Đạn đạo trong nòng", "Yaw of Repose": "Góc lệch dừng"}
TEXT = (
    "Chương trình bày nội đạn học (interior ballistics) với 3 phương pháp và áp suất 292 psi. "
    "Khái niệm yaw of repose được dùng ở đây."
)


def _llm(reply):
    llm = MagicMock()
    llm.chat_completion = AsyncMock(return_value=reply)
    return llm


class TestSafeRevision:
    def test_a_rewrite_that_only_swaps_terms_is_accepted(self):
        revised = TEXT.replace("nội đạn học", "Đạn đạo trong nòng")

        assert safe_revision(TEXT, revised)

    def test_a_changed_number_is_rejected(self):
        assert not safe_revision(TEXT, TEXT.replace("292", "300"))

    def test_a_much_shorter_answer_is_rejected(self):
        assert not safe_revision(TEXT, "Đã sửa.")

    def test_an_empty_answer_is_rejected(self):
        assert not safe_revision(TEXT, "")


class TestEnforceTermbase:
    @pytest.mark.asyncio
    async def test_the_prompt_lists_only_the_terms_that_occur(self):
        llm = _llm(TEXT)

        await enforce_termbase(llm, TEXT, {**GLOSSARY, "Shock Physics": "Vật lý sóng va đập"})

        prompt = llm.chat_completion.await_args.args[0]
        assert "Interior Ballistics → Đạn đạo trong nòng" in prompt
        assert "Shock Physics" not in prompt

    @pytest.mark.asyncio
    async def test_a_safe_rewrite_replaces_the_text(self):
        revised = TEXT.replace("nội đạn học", "Đạn đạo trong nòng").replace(
            "yaw of repose", "góc lệch dừng"
        )

        assert await enforce_termbase(_llm(revised), TEXT, GLOSSARY) == revised

    @pytest.mark.asyncio
    async def test_an_unsafe_rewrite_keeps_the_original(self):
        assert await enforce_termbase(_llm(TEXT.replace("292", "300")), TEXT, GLOSSARY) == TEXT

    @pytest.mark.asyncio
    async def test_a_text_with_none_of_the_terms_costs_no_call(self):
        llm = _llm("x")

        assert await enforce_termbase(llm, "Không có thuật ngữ nào.", GLOSSARY) == (
            "Không có thuật ngữ nào."
        )
        assert llm.chat_completion.await_count == 0

    @pytest.mark.asyncio
    async def test_a_failed_call_keeps_the_original(self):
        llm = MagicMock()
        llm.chat_completion = AsyncMock(side_effect=RuntimeError("down"))

        assert await enforce_termbase(llm, TEXT, GLOSSARY) == TEXT


class TestWiredIntoTheDigest:
    @pytest.mark.asyncio
    async def test_every_chapter_text_goes_through_the_pass(self):
        from unittest.mock import patch

        from services.main_content_service import MainContentService

        chapters = [{"number": 1, "content": TEXT}, {"number": 2, "content": "Không có gì."}]
        fixed = TEXT.replace("nội đạn học", "Đạn đạo trong nòng")

        with patch("services.main_content_service.enforce_termbase", new=AsyncMock(
            side_effect=lambda llm, text, glossary: fixed if text == TEXT else text
        )):
            await MainContentService()._enforce_terms(MagicMock(), chapters, GLOSSARY)

        assert chapters[0]["content"] == fixed
        assert chapters[1]["content"] == "Không có gì."

    @pytest.mark.asyncio
    async def test_an_empty_glossary_costs_nothing(self):
        from services.main_content_service import MainContentService

        llm = _llm("x")
        chapters = [{"number": 1, "content": TEXT}]

        await MainContentService()._enforce_terms(llm, chapters, {})

        assert llm.chat_completion.await_count == 0

    @pytest.mark.asyncio
    async def test_a_glitched_chapter_is_fixed_even_without_a_glossary(self):
        from services.main_content_service import MainContentService

        fixed = "Bộ nghịch lưu nối song song 2 tụ."
        llm = _llm(fixed)
        chapters = [{"number": 1, "content": "Bộ nghịch lưu nối song렬 2 tụ."}]

        await MainContentService()._enforce_terms(llm, chapters, {})

        assert chapters[0]["content"] == fixed


class TestTheAbstractGoesThroughThePassToo:
    @pytest.mark.asyncio
    async def test_the_composed_abstract_is_worded_by_the_termbase(self):
        import copy
        import json
        from pathlib import Path
        from unittest.mock import patch

        from services.domain_context import DomainContext, _current
        from services.summarization_service import compose_document_summary

        fixture = Path(__file__).parents[2] / "fixtures" / "trees" / "ballistics_headings.json"
        if not fixture.exists():
            pytest.skip("book fixture is not shipped with the repository")
        tree = copy.deepcopy(json.loads(fixture.read_text(encoding="utf-8")))

        def label(node):
            node["summary"] = f"Tóm tắt của {node['title']}."
            for child in node.get("children") or []:
                label(child)

        label(tree)
        _current.set(
            DomainContext({}, {"Interior Ballistics": {"vi": "Đạn đạo trong nòng", "en": "x"}})
        )
        llm = _llm("Tài liệu về nội đạn học (interior ballistics).")
        llm.count_tokens = MagicMock(side_effect=lambda t: max(1, len(t) // 4))
        llm.encoding = None

        with patch(
            "services.summarization_service.enforce_termbase",
            new=AsyncMock(return_value="Tài liệu về Đạn đạo trong nòng (interior ballistics)."),
        ) as enforce:
            result = await compose_document_summary(llm, tree)

        assert result == "Tài liệu về Đạn đạo trong nòng (interior ballistics)."
        assert enforce.await_args.args[2] == {"Interior Ballistics": "Đạn đạo trong nòng"}
        _current.set(DomainContext())


class TestRepeatsIntroducedByTheRewrite:
    """Bộ 2, 02-12-2026: «IPT System → Hệ thống truyền tải…» thay «IPT» trong «các hệ
    thống IPT» thành «các hệ thống Hệ thống truyền tải…»; tương tự «cấu trúc cấu trúc»,
    «chế độ Chế độ» ở hai sách khác."""

    @pytest.mark.asyncio
    async def test_a_phrase_doubled_by_the_term_swap_is_collapsed(self):
        text = "Thiết kế cho các hệ thống IPT tần số cao gồm 3 bộ phát và 2 bộ thu."
        reply = "Thiết kế cho các hệ thống Hệ thống IPT tần số cao gồm 3 bộ phát và 2 bộ thu."

        result = await enforce_termbase(_llm(reply), text, {"IPT": "Hệ thống IPT"})

        assert result == "Thiết kế cho các hệ thống IPT tần số cao gồm 3 bộ phát và 2 bộ thu."

    @pytest.mark.asyncio
    async def test_a_repeat_already_in_the_source_text_is_kept(self):
        text = "Dòng điện dần dần tăng trong mạch IPT, đạt 5 A."
        reply = "Dòng điện dần dần tăng trong mạch truyền tải IPT, đạt 5 A."

        result = await enforce_termbase(_llm(reply), text, {"IPT": "truyền tải IPT"})

        assert "dần dần" in result


class TestStrayScript:
    """Bộ 2: Gemma viết «điện압», «song렬», «khắc복» — chữ Hàn dính vào âm Hán-Việt."""

    @pytest.mark.asyncio
    async def test_glued_foreign_characters_are_rewritten(self):
        text = "Bộ biến đổi boost với chuyển mạch điện압 bằng 0 và kết nối song렬 2 tụ."
        fixed = "Bộ biến đổi boost với chuyển mạch điện áp bằng 0 và kết nối song song 2 tụ."
        llm = _llm(fixed)

        assert await fix_stray_script(llm, text) == fixed
        prompt = llm.chat_completion.await_args.args[0]
        assert "điện압" in prompt and "song렬" in prompt

    @pytest.mark.asyncio
    async def test_clean_text_makes_no_call(self):
        llm = _llm("x")
        text = "Bộ biến đổi boost với 2 tụ."

        assert await fix_stray_script(llm, text) == text
        llm.chat_completion.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_standalone_source_script_is_not_a_glitch(self):
        """A Chinese source term quoted on its own is legitimate."""
        llm = _llm("x")
        text = "Thuật ngữ điện tử công suất (电力电子) được dùng 3 lần."

        assert await fix_stray_script(llm, text) == text
        llm.chat_completion.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_an_answer_that_still_has_the_glitch_keeps_the_text(self):
        text = "Mạch dùng điện압 12 V."

        assert await fix_stray_script(_llm("Mạch dùng điện압 cao 12 V."), text) == text


class TestTermEcho:
    """A term pasted right after its own lowercase head: «hai chế độ Chế độ dẫn gián
    đoạn» (slyu036a, written that way by the model itself, not the termbase pass)."""

    @pytest.mark.parametrize(
        "text, expected",
        [
            ("trong hai chế độ Chế độ dẫn gián đoạn", "trong hai chế độ dẫn gián đoạn"),
            ("cho các hệ thống Hệ thống truyền tải", "cho các hệ thống truyền tải"),
        ],
    )
    def test_the_echo_is_collapsed(self, text, expected):
        assert collapse_term_echo(text) == expected

    @pytest.mark.parametrize(
        "text",
        [
            "để tái cấu trúc cấu trúc mạch",  # tái cấu trúc + cấu trúc mạch
            "kết nối nối tiếp hai tụ",  # kết nối + nối tiếp
            "thuộc Khoa Khoa học và Kỹ thuật",
            "do ứng ứng suất nhiệt",
            "dòng điện dần dần tăng",
        ],
    )
    def test_compound_boundaries_are_left_alone(self, text):
        assert collapse_term_echo(text) == text
