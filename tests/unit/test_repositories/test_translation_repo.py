"""Unit tests for translation list deduplication."""

from unittest.mock import MagicMock, patch

from data.repositories.translation_repo import TranslationRepository


def _row(tid: str, lang: str, status: str = "FAILED"):
    t = MagicMock()
    t.id = tid
    t.target_language = lang
    t.status = status
    t.created_at = None
    return t


class TestTranslationRepositoryList:
    def test_list_returns_one_per_language(self):
        db = MagicMock()
        rows = [
            _row("T1", "vi", "FAILED"),
            _row("T2", "vi", "COMPLETED"),
            _row("T3", "en", "COMPLETED"),
        ]
        db.query.return_value.options.return_value.filter.return_value.order_by.return_value.all.return_value = (
            rows
        )
        repo = TranslationRepository(db)
        result = repo.list("DOC_001")
        assert len(result) == 2
        langs = {t.target_language for t in result}
        assert langs == {"vi", "en"}


class TestTranslationRepositoryUpdate:
    def test_override_resyncs_the_offloaded_search_vector(self):
        db = MagicMock()
        row = _row("T1", "vi", "COMPLETED")
        db.query.return_value.filter.return_value.first.return_value = row

        with patch("data.repositories.translation_repo.sync_offloaded_vector") as sync:
            TranslationRepository(db).update("T1", "DOC_001", "bản sửa")

        assert row.translated_content == "bản sửa"
        sync.assert_called_once_with(db, row)
