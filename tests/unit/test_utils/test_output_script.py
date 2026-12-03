"""Hangul/CJK/kana/Thai tokens are banned while a digest stage writes Vietnamese.

Set 2, 2026-12-02: Gemma wrote «điện압», «song렬», «khắc복», «chiếu팅» in 4 of 11
digests — each glitch is one Hangul token (압 = id 240976). A post-hoc rewrite
catches them; banning the tokens at sampling time stops them being written.
The ban must never reach translation (it may target zh/ja/ko) nor a document
whose own language uses those scripts.
"""

import asyncio
import contextvars
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from utils import output_script
from utils.output_script import foreign_script_logit_bias, set_vietnamese_output


@pytest.fixture
def token_file(tmp_path, monkeypatch):
    path = tmp_path / "ids.json"
    path.write_text(json.dumps({"model": "gemma-4-26b", "vocab_size": 9, "token_ids": [3, 7]}))
    monkeypatch.setattr(output_script.settings, "ai_foreign_script_token_ids_file", str(path))
    output_script._load.cache_clear()
    yield path
    output_script._load.cache_clear()


def _in_fresh_context(fn):
    """Run ``fn`` in its own ContextVar scope, as a separate asyncio task would."""
    return contextvars.copy_context().run(fn)


class TestWhenTheBanApplies:
    def test_a_vietnamese_stage_on_an_english_document_bans_the_tokens(self, token_file):
        def stage():
            set_vietnamese_output("en")
            return foreign_script_logit_bias("gemma-4-26b")

        assert _in_fresh_context(stage) == [[3, False], [7, False]]

    @pytest.mark.parametrize("lang", ["zh", "ja", "ko", "th", "zh-CN"])
    def test_a_document_written_in_those_scripts_is_left_alone(self, token_file, lang):
        def stage():
            set_vietnamese_output(lang)
            return foreign_script_logit_bias("gemma-4-26b")

        assert _in_fresh_context(stage) is None

    def test_outside_a_digest_stage_nothing_is_banned(self, token_file):
        """Translation never calls set_vietnamese_output."""
        assert _in_fresh_context(lambda: foreign_script_logit_bias("gemma-4-26b")) is None

    def test_a_list_built_for_another_model_is_not_used(self, token_file):
        """Token ids are vocabulary-specific: on another model they would ban random words."""

        def stage():
            set_vietnamese_output("en")
            return foreign_script_logit_bias("qwen3-32b")

        assert _in_fresh_context(stage) is None

    def test_no_list_file_means_no_ban(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            output_script.settings, "ai_foreign_script_token_ids_file", str(tmp_path / "none.json")
        )
        output_script._load.cache_clear()

        def stage():
            set_vietnamese_output("en")
            return foreign_script_logit_bias("gemma-4-26b")

        assert _in_fresh_context(stage) is None


class TestTheClientSendsIt:
    @pytest.mark.asyncio
    async def test_the_ban_rides_in_extra_body(self, token_file):
        from core.pageindex.llm.openai_client import OpenAIClient

        client = OpenAIClient.__new__(OpenAIClient)
        client.model = "gemma-4-26b"
        client._semaphore = asyncio.Semaphore(1)
        response = MagicMock()
        response.choices = [MagicMock(message=MagicMock(content="ok"), finish_reason="stop")]
        client.client = MagicMock()
        client.client.chat.completions.create = AsyncMock(return_value=response)

        set_vietnamese_output("en")
        await client.chat_completion("p")
        await client.chat_completion_with_finish_reason("p")

        for call in client.client.chat.completions.create.await_args_list:
            assert call.kwargs["extra_body"]["logit_bias"] == [[3, False], [7, False]]


class TestDigestStagesTurnItOn:
    @pytest.mark.parametrize("lang, banned", [("en", True), ("ru", True), ("zh", False)])
    def test_use_domain_context_sets_the_flag_from_the_document_language(
        self, token_file, monkeypatch, lang, banned
    ):
        from services import domain_context

        monkeypatch.setattr(
            domain_context,
            "load_domain_context",
            lambda _doc: domain_context.DomainContext(source_language=lang),
        )

        def stage():
            domain_context.use_domain_context("DOC_X")
            return foreign_script_logit_bias("gemma-4-26b")

        assert (_in_fresh_context(stage) is not None) is banned
