"""
Unit tests for SearchService pagination correctness.
"""

import re
from unittest.mock import MagicMock, patch

import pytest

from services.search_service import SearchService


def _make_doc(doc_id, title, **kwargs):
    d = MagicMock()
    d.id = doc_id
    d.title = title
    d.original_filename = kwargs.get("original_filename", f"{title}.pdf")
    d.format = kwargs.get("format", "pdf")
    d.total_pages = kwargs.get("total_pages", 10)
    d.processing_status = kwargs.get("processing_status", "EXTRACTED")
    d.source_language = kwargs.get("source_language", "en")
    d.created_at = kwargs.get("created_at", None)
    return d


class TestSearchPagination:
    def test_page2_returns_different_items(self):
        """page=2 must slice into items beyond the first page."""
        svc = SearchService()
        docs = [_make_doc(f"DOC_{i:03d}", f"machine learning paper {i}") for i in range(8)]

        db = MagicMock()
        db.query.return_value.filter.return_value.ilike = MagicMock()
        db.query.return_value.filter.return_value.all.return_value = docs
        db.query.return_value.filter.return_value.order_by.return_value.all.return_value = []

        with patch.object(svc, "_visible_doc_ids", return_value=None):
            r1 = svc.search(db, "machine", search_in=["title"], limit=3, offset=0, is_admin=True)
            r2 = svc.search(db, "machine", search_in=["title"], limit=3, offset=3, is_admin=True)

        ids_p1 = [r["id"] for r in r1["items"]]
        ids_p2 = [r["id"] for r in r2["items"]]

        assert r1["total"] == 8
        assert r2["total"] == 8
        assert len(ids_p1) == 3
        assert len(ids_p2) == 3
        assert ids_p1 != ids_p2, "page 1 and page 2 returned the same items — pagination bug"

    def test_last_page_returns_remainder(self):
        """offset 6 of 8 items with limit=3 should return 2 items."""
        svc = SearchService()
        docs = [_make_doc(f"DOC_{i:03d}", f"title {i}") for i in range(8)]

        db = MagicMock()
        db.query.return_value.filter.return_value.all.return_value = docs
        db.query.return_value.filter.return_value.order_by.return_value.all.return_value = []

        with patch.object(svc, "_visible_doc_ids", return_value=None):
            r = svc.search(db, "title", search_in=["title"], limit=3, offset=6, is_admin=True)

        assert r["total"] == 8
        assert len(r["items"]) == 2

    def test_items_use_document_list_shape(self):
        """Each hit must expose ``id`` (not document_id) plus list metadata."""
        svc = SearchService()
        doc = _make_doc("DOC_001", "Alpha paper")

        db = MagicMock()
        db.query.return_value.filter.return_value.all.return_value = [doc]
        db.query.return_value.filter.return_value.order_by.return_value.all.return_value = []

        with patch.object(svc, "_visible_doc_ids", return_value=None):
            r = svc.search(db, "Alpha", search_in=["title"], limit=5, offset=0, is_admin=True)

        assert len(r["items"]) == 1
        item = r["items"][0]
        assert item["id"] == "DOC_001"
        assert item["title"] == "Alpha paper"
        assert item["format"] == "pdf"
        assert item["processing_status"] == "EXTRACTED"
        assert item["match_field"] == "title"
        assert "document_id" not in item


def _filter_sql(db, dialect, inline_params=False) -> str:
    """Compile every clause passed to a ``.filter(...)`` on the mocked session.

    *inline_params* quotes the bound values into the SQL (REGCONFIG has no
    literal renderer, so ``literal_binds`` cannot)."""
    from sqlalchemy.sql import ClauseElement

    parts = []
    for call in db.mock_calls:
        if not call[0].endswith("filter"):
            continue
        for arg in call.args:
            if isinstance(arg, ClauseElement):
                compiled = arg.compile(dialect=dialect)
                if inline_params:
                    parts.append(str(compiled) % {k: f"'{v}'" for k, v in compiled.params.items()})
                else:
                    parts.append(str(compiled))
    # SQLAlchemy 2.1 renders explicit casts ('simple'::REGCONFIG); 2.0 does not.
    return re.sub(r"::[A-Z]+", "", "\n".join(parts))


def _search_postgres(search_in, query="điện", inline_params=False):
    from sqlalchemy.dialects import postgresql

    db = MagicMock()
    db.get_bind.return_value.dialect.name = "postgresql"
    with patch.object(SearchService, "_visible_doc_ids", return_value=None):
        SearchService().search(db, query, search_in=search_in, is_admin=True)
    return _filter_sql(db, postgresql.dialect(), inline_params)


def _chunk_match(source_id, fk, query):
    return (
        f"{source_id} IN (SELECT search_chunks.{fk} FROM search_chunks "
        f"WHERE search_chunks.tsv @@ phraseto_tsquery('simple', '{query}'))"
    )


_CONTENT = ("digitized_texts.id", "digitized_text_id")
_TRANSLATION = ("translations.id", "translation_id")


class TestSearchQueryShape:
    """Word search reads the GIN-indexed chunk vectors (data/search_vectors.py), so no
    plan re-parses the text and no phrase falls past the tsvector position cap."""

    def test_postgres_content_matches_its_chunks(self):
        sql = " ".join(_search_postgres(["content"], inline_params=True).split())
        assert _chunk_match(*_CONTENT, "điện") in sql
        assert "to_tsvector" not in sql
        assert "_tsv" not in sql

    def test_postgres_translations_match_their_chunks(self):
        sql = " ".join(_search_postgres(["translations"], inline_params=True).split())
        assert _chunk_match(*_TRANSLATION, "điện") in sql
        assert "ILIKE" not in sql.upper()
        assert "_tsv" not in sql

    def test_han_characters_are_separate_adjacent_words(self):
        """'simple' keeps a Han run as one token; each character is its own word, and
        the query needs them next to each other (建模 matches, 模建 does not)."""
        sql = " ".join(_search_postgres(["content"], "建模", inline_params=True).split())
        assert _chunk_match(*_CONTENT, " 建 模 ") in sql
        assert "plainto_tsquery" not in sql

    def test_whitespace_pieces_are_anded_per_text_not_per_chunk(self):
        """Each piece is a phrase inside one chunk; the pieces may sit on different
        pages, so the AND is over the text's chunks, as it was over the whole text."""
        sql = " ".join(_search_postgres(["content"], "Simulink  模型", inline_params=True).split())
        assert (
            f"{_chunk_match(*_CONTENT, 'Simulink')} AND {_chunk_match(*_CONTENT, ' 模 型 ')}"
        ) in sql

    def test_latin_words_keep_plainto_semantics(self):
        """'biến tần' is still 'biến' & 'tần' (any order), as plainto_tsquery gave."""
        sql = " ".join(_search_postgres(["translations"], " biến tần ", inline_params=True).split())
        assert (
            f"{_chunk_match(*_TRANSLATION, 'biến')} AND {_chunk_match(*_TRANSLATION, 'tần')}"
        ) in sql

    def test_a_piece_without_words_is_ignored_like_before(self):
        """'simple' gives '---' no words; && used to drop it from the query."""
        sql = " ".join(_search_postgres(["content"], "SKiM ---", inline_params=True).split())
        assert _chunk_match(*_CONTENT, "SKiM") in sql
        assert "'---'" not in sql

    def test_a_query_without_words_matches_nothing(self):
        sql = " ".join(_search_postgres(["content"], "--- +", inline_params=True).split())
        assert "search_chunks" not in sql
        assert "false" in sql.lower()

    def test_snippet_finds_a_contiguous_chinese_query(self):
        text = "前言" * 80 + "基于Simulink的建模与仿真研究方法" + "结论" * 80
        snippet = SearchService._extract_snippet(text, "建模")
        assert "建模与仿真" in snippet
        assert snippet.startswith("...") and snippet.endswith("...")


class TestSearchSqliteFallback:
    """Without Postgres the same searches fall back to substring ILIKE."""

    def _seed(self, session):
        from data.db_models import DigitizedText, Document, Translation, User

        session.add(User(id="USR_901", username="u901", email="u901@x", password_hash="x"))
        for doc_id in ("DOC_901", "DOC_902"):
            session.add(Document(id=doc_id, user_id="USR_901", title=f"t{doc_id}", format="pdf"))
        session.add(
            DigitizedText(
                id="DT_901", document_id="DOC_901", normalized_content="Hệ thống điện mặt trời"
            )
        )
        session.add(
            Translation(
                id="TR_902",
                document_id="DOC_902",
                target_language="vi",
                translated_content="Bộ biến tần inverter ba pha",
            )
        )
        session.flush()

    def test_content_and_translations_found_by_substring(self, test_db_session):
        self._seed(test_db_session)
        svc = SearchService()
        content = svc.search(test_db_session, "điện", search_in=["content"], is_admin=True)
        trans = svc.search(test_db_session, "inverter", search_in=["translations"], is_admin=True)
        assert [i["id"] for i in content["items"]] == ["DOC_901"]
        assert [i["match_field"] for i in trans["items"]] == ["translations"]
        assert [i["id"] for i in trans["items"]] == ["DOC_902"]

    def test_chinese_still_matches_by_substring(self, test_db_session):
        from data.db_models import DigitizedText

        self._seed(test_db_session)
        test_db_session.add(
            DigitizedText(
                id="DT_902", document_id="DOC_902", normalized_content="建模与仿真研究方法"
            )
        )
        test_db_session.flush()
        svc = SearchService()
        hit = svc.search(test_db_session, "建模", search_in=["content"], is_admin=True)
        miss = svc.search(test_db_session, "模建", search_in=["content"], is_admin=True)
        assert [i["id"] for i in hit["items"]] == ["DOC_902"]
        assert miss["items"] == []

    def test_matches_load_only_the_text_the_snippet_needs(self, test_db_session):
        """Hits must not pull ocr_content / translated_elements (megabytes per row)."""
        from sqlalchemy import event

        self._seed(test_db_session)
        statements = []
        engine = test_db_session.get_bind()

        def _record(conn, cursor, statement, params, context, executemany):
            statements.append(statement)

        event.listen(engine, "before_cursor_execute", _record)
        try:
            SearchService().search(
                test_db_session, "inverter", search_in=["content", "translations"], is_admin=True
            )
        finally:
            event.remove(engine, "before_cursor_execute", _record)

        content_sql = next(s for s in statements if "FROM digitized_texts" in s)
        trans_sql = next(s for s in statements if "FROM translations" in s)
        assert "digitized_texts.ocr_content AS" not in content_sql
        assert "translations.translated_elements AS" not in trans_sql

    def test_offloaded_translation_snippet_reads_minio(self, test_db_session):
        from sqlalchemy import true

        from data.db_models import Translation

        self._seed(test_db_session)
        test_db_session.add(
            Translation(
                id="TR_903",
                document_id="DOC_901",
                target_language="vi",
                translated_content=None,
                translated_content_key="documents/DOC_901/translations/TR_903.md",
            )
        )
        test_db_session.flush()
        storage = MagicMock()
        storage.exists.return_value = True
        storage.get_bytes.return_value = "Bộ nghịch lưu inverter một pha".encode()

        with (
            patch.object(SearchService, "_word_match", return_value=true()),
            patch("utils.content_storage.get_object_storage", return_value=storage),
        ):
            hit = SearchService().search(
                test_db_session, "inverter", search_in=["translations"], is_admin=True
            )

        snippets = {i["id"]: i["snippet"] for i in hit["items"]}
        assert snippets["DOC_901"] == "Bộ nghịch lưu inverter một pha"


def _reference_snippet(text: str, query: str, context: int = 100) -> str:
    """The snippet as search built it before caching: lower() over the whole text."""
    lower_text = text.lower()
    idx = lower_text.find(query.lower())
    if idx == -1:
        return text[:200] + ("..." if len(text) > 200 else "")
    start = max(0, idx - context)
    end = min(len(text), idx + len(query) + context)
    snippet = text[start:end]
    if start > 0:
        snippet = "..." + snippet
    if end < len(text):
        snippet = snippet + "..."
    return snippet


def _selects(statement: str, column: str) -> bool:
    """True when `column` is in the statement's select list (not only its WHERE).

    Matches on the select list rather than on SQLAlchemy's label syntax, which
    differs between 2.0 and 2.1."""
    m = re.match(r"\s*SELECT\s+(.*?)\s+FROM\s", statement, re.S | re.I)
    return bool(m) and re.search(re.escape(column) + r"(?![\w])", m.group(1)) is not None


class TestSnippetCache:
    """Snippets cut from a text read once per row version, not once per search."""

    @pytest.fixture(autouse=True)
    def _clear(self):
        from services.search_service import snippet_cache

        snippet_cache.clear()
        yield
        snippet_cache.clear()

    def _seed(self, session, texts):
        """One document per text; even rows offloaded (content in MinIO), odd rows inline."""
        from data.db_models import DigitizedText, Document, Translation, User

        session.add(User(id="USR_951", username="u951", email="u951@x", password_hash="x"))
        blobs = {}
        for i, text in enumerate(texts):
            doc_id = f"DOC_95{i}"
            session.add(Document(id=doc_id, user_id="USR_951", title=f"t{doc_id}", format="pdf"))
            key = f"documents/{doc_id}/normalized.md" if i % 2 == 0 else None
            if key:
                blobs[key] = text
            session.add(
                DigitizedText(
                    id=f"DT_95{i}",
                    document_id=doc_id,
                    normalized_content=None if key else text,
                    normalized_content_key=key,
                )
            )
            tkey = f"documents/{doc_id}/translations/TR_95{i}.md" if i % 2 == 0 else None
            if tkey:
                blobs[tkey] = text.upper()
            session.add(
                Translation(
                    id=f"TR_95{i}",
                    document_id=doc_id,
                    target_language="vi",
                    translated_content=None if tkey else text.upper(),
                    translated_content_key=tkey,
                )
            )
        session.flush()
        storage = MagicMock()
        storage.exists.return_value = True
        storage.get_bytes.side_effect = lambda key: blobs[key].encode()
        return storage

    def _search(self, session, storage, query, search_in, **kw):
        from sqlalchemy import true

        from data.db_models import Document

        # Every row "matches"; the scope keeps out rows other tests left in the shared DB.
        with (
            patch.object(SearchService, "_word_match", return_value=true()),
            patch("utils.content_storage.get_object_storage", return_value=storage),
        ):
            return SearchService().search(
                session,
                query,
                search_in=search_in,
                scope=Document.user_id == "USR_951",
                **kw,
            )

    def test_full_text_read_once_per_row_version(self, test_db_session):
        from sqlalchemy import event

        from data.db_models import DigitizedText

        storage = self._seed(test_db_session, ["alpha điện beta", "gamma điện delta"])
        statements = []
        engine = test_db_session.get_bind()

        def _record(conn, cursor, statement, params, context, executemany):
            statements.append(statement)

        event.listen(engine, "before_cursor_execute", _record)
        try:
            for query in ("điện", "alpha", "ĐIỆN"):
                self._search(test_db_session, storage, query, ["content"])
                self._search(test_db_session, storage, query, ["translations"])
        finally:
            event.remove(engine, "before_cursor_execute", _record)

        # Three searches per field: one MinIO read per offloaded row (DT_950, TR_950) and
        # one load of the inline text column per row (it is NULL for the offloaded one).
        assert sorted(c.args[0] for c in storage.get_bytes.call_args_list) == [
            "documents/DOC_950/normalized.md",
            "documents/DOC_950/translations/TR_950.md",
        ]
        assert sum(_selects(s, "digitized_texts.normalized_content") for s in statements) == 2
        assert sum(_selects(s, "translations.translated_content") for s in statements) == 2

        # A new row version is read again, once.
        test_db_session.get(DigitizedText, "DT_950").normalized_content_key = "documents/x.md"
        test_db_session.flush()
        storage.get_bytes.side_effect = lambda key: b"rewritten \xc4\x91i\xe1\xbb\x87n text"
        for _ in range(2):
            hit = self._search(test_db_session, storage, "điện", ["content"])
        assert storage.get_bytes.call_count == 3
        assert {i["id"]: i["snippet"] for i in hit["items"]}["DOC_950"] == "rewritten điện text"

    def test_snippets_are_built_only_for_the_returned_page(self, test_db_session):
        storage = self._seed(test_db_session, ["a điện", "b điện", "c điện", "d điện"])
        hit = self._search(test_db_session, storage, "điện", ["content"], limit=1, offset=2)
        assert hit["total"] == 4
        assert len(hit["items"]) == 1
        assert storage.get_bytes.call_count == 1

    def test_snippet_output_is_identical_to_the_full_text_scan(self, test_db_session):
        long = "Mở đầu. " * 40
        texts = [
            long + "Hệ thống ĐIỆN mặt trời" + long,  # centred, both ellipses
            "điện ở đầu " + long,  # match at the start
            long + "cuối là điện",  # match at the end
            "İİİ" * 30 + " Hệ thống điện " + "x" * 300,  # lower() lengthens İ: same quirk
            long + "tần số của bộ biến",  # pieces matched out of order: no substring
            "ngắn",  # short text, no match
        ]
        storage = self._seed(test_db_session, texts)
        for query in ("điện", "ĐIỆN", "biến tần", "İİ"):
            for field, source in (("content", texts), ("translations", [t.upper() for t in texts])):
                for _ in range(2):  # cold, then cached
                    hit = self._search(test_db_session, storage, query, [field])
                    got = {i["id"]: i["snippet"] for i in hit["items"]}
                    want = {
                        f"DOC_95{i}": _reference_snippet(t, query) for i, t in enumerate(source)
                    }
                    assert got == want, (field, query)

    def test_match_queries_select_only_their_own_row(self, test_db_session):
        """The document's updated_at (part of the text version) comes from a separate
        query: selecting it in the match query changes the Postgres plan, and the
        unordered hits then come back in a different order."""
        from sqlalchemy import event

        storage = self._seed(test_db_session, ["a điện"])
        statements = []
        engine = test_db_session.get_bind()

        def _record(conn, cursor, statement, params, context, executemany):
            statements.append(statement)

        event.listen(engine, "before_cursor_execute", _record)
        try:
            self._search(test_db_session, storage, "điện", ["content", "translations"])
        finally:
            event.remove(engine, "before_cursor_execute", _record)

        content_sql = next(s for s in statements if "FROM digitized_texts" in s)
        trans_sql = next(s for s in statements if "FROM translations" in s)
        for sql in (content_sql, trans_sql):
            select_list = re.split(r"\sFROM\s", sql)[0]
            assert "documents." not in select_list
            assert "normalized_content AS" not in select_list
            assert "translated_content AS" not in select_list
