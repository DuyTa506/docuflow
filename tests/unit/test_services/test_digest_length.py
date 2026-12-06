"""The digest's length is chosen per document: short, concise or detailed.

The proposal promises summaries of adjustable length ("ngắn, gọn, chi tiết");
the digest pipeline wrote one fixed length (the template's 10–15 sentence
abstract). The choice is stored on the document when the digest is started, so
queued and resumed runs keep it, and every stage reads it with the domain
context. ``concise`` is today's length.
"""

import asyncio
import contextvars
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from utils.digest_format import (
    DEFAULT_DIGEST_LENGTH,
    abstract_sentence_range,
    chapter_length,
    normalize_digest_length,
)


class TestTargets:
    def test_concise_is_the_template_length(self):
        assert DEFAULT_DIGEST_LENGTH == "concise"
        assert abstract_sentence_range("concise") == (10, 15)

    def test_lengths_are_ordered(self):
        short, concise, detailed = (
            abstract_sentence_range(x) for x in ("short", "concise", "detailed")
        )
        assert short[1] < concise[0] and concise[1] < detailed[0]

    def test_chapters_follow_the_same_order(self):
        for important in (False, True):
            caps = [chapter_length(x, important)[1] for x in ("short", "concise", "detailed")]
            assert caps[0] < caps[1] < caps[2]
        assert chapter_length("concise", False)[0] == "5-8 sentences (~120-180 words)"

    @pytest.mark.parametrize("value", [None, "", "huge"])
    def test_unknown_or_missing_means_concise(self, value):
        assert normalize_digest_length(value) == "concise"


class TestStagesReadIt:
    def test_the_domain_context_carries_it(self):
        from services import domain_context

        row = MagicMock(domain_profile={}, termbase={}, source_language="en", digest_length="short")
        session = MagicMock()
        session.__enter__.return_value.query.return_value.filter.return_value.first.return_value = (
            row
        )

        def stage():
            domain_context.use_domain_context("DOC_001")
            return domain_context.current_digest_length()

        with patch.object(domain_context, "get_db_manager") as manager:
            manager.return_value.session.return_value = session
            # A fresh context: the stage also switches on Vietnamese-only output.
            assert contextvars.copy_context().run(stage) == "short"

    def test_a_short_abstract_is_not_stretched_to_the_concise_length(self):
        from services import domain_context
        from services.summarization_service import _expand_short_abstract

        six = "Câu một. Câu hai. Câu ba. Câu bốn. Câu năm. Câu sáu."
        llm = MagicMock()
        llm.chat_completion = AsyncMock(return_value=" ".join(["Câu dài hơn."] * 12))

        domain_context._current.set(domain_context.DomainContext(digest_length="short"))
        assert asyncio.run(_expand_short_abstract(llm, six, "outline", "")) == six

        domain_context._current.set(domain_context.DomainContext(digest_length="concise"))
        assert asyncio.run(_expand_short_abstract(llm, six, "outline", "")) != six
        domain_context._current.set(domain_context.DomainContext())

    def test_chapter_budget_follows_it(self):
        from services import domain_context
        from services.main_content_service import _entry_budget

        budgets = []
        for length in ("short", "concise", "detailed"):
            domain_context._current.set(domain_context.DomainContext(digest_length=length))
            budgets.append(_entry_budget({"share": 0.1}))
        domain_context._current.set(domain_context.DomainContext())

        assert budgets[0][1] < budgets[1][1] < budgets[2][1]
        assert budgets[1][0] == "5-8 sentences (~120-180 words)"


class TestQualityWarning:
    def test_the_sentence_warning_follows_the_chosen_length(self):
        from services.pipeline.quality import abstract_length_warning

        assert abstract_length_warning(6, "short") is None
        assert abstract_length_warning(6, "concise") == "Tóm tắt có ~6 câu (mục tiêu 10–15)"
        assert abstract_length_warning(12, "concise") is None
        assert abstract_length_warning(12, "detailed") == "Tóm tắt có ~12 câu (mục tiêu 18–25)"
        assert abstract_length_warning(0, "concise") is None


class TestChapterCheckpoints:
    """A re-run resumes from the chapters already stored; at another length they are stale.

    0471208140 re-run at "short": the abstract shrank from 14 to 5 sentences but 7
    of 8 chapters were the stored concise ones.
    """

    def _load(self, stored_details, length):
        from services import domain_context, main_content_service

        row = MagicMock(details=stored_details)
        session = MagicMock()
        session.__enter__.return_value.query.return_value.filter.return_value.first.return_value = (
            row
        )

        def run():
            domain_context._current.set(domain_context.DomainContext(digest_length=length))
            with patch.object(main_content_service, "get_db_manager") as manager:
                manager.return_value.session.return_value = session
                return main_content_service._load_checkpoint_chapters("MC_1")

        return contextvars.copy_context().run(run)

    CHAPTER = {"resume_key": "n1", "title": "Ch 1", "content": "..."}

    def test_chapters_written_at_another_length_are_not_reused(self):
        assert self._load({"chapters": [self.CHAPTER], "digest_length": "concise"}, "short") == {}

    def test_chapters_at_the_same_length_are(self):
        stored = {"chapters": [self.CHAPTER], "digest_length": "short"}
        assert list(self._load(stored, "short")) == ["n1"]

    def test_untagged_chapters_were_written_at_the_template_length(self):
        assert list(self._load({"chapters": [self.CHAPTER]}, "concise")) == ["n1"]
        assert self._load({"chapters": [self.CHAPTER]}, "detailed") == {}
