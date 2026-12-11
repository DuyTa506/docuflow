"""Search words behind content / translation search: bounded chunks (Alembic 011,
``data/search_vectors.py``) and the whole-text columns they replace (007/008/009)."""

import importlib.util
import re
from pathlib import Path
from unittest.mock import MagicMock, patch

from data.database import DatabaseManager
from data.db_models import DigitizedText, SearchChunk, Translation
from data.search_vectors import (
    CHUNK_OVERLAP_WORDS,
    CHUNK_WORDS,
    chunk_text,
    query_pieces,
    space_han,
    sync_search_chunks,
)

_VERSIONS = Path(__file__).resolve().parents[3] / "alembic" / "versions"

_HAN = "regexp_replace(coalesce({}, ''), '([㐀-䶿一-鿿豈-﫿])', ' \\1 ', 'g')"

# What 008 created: whole-text generated columns, Han characters spaced out.
_EXPECTED = [
    "ALTER TABLE digitized_texts ADD COLUMN IF NOT EXISTS normalized_content_tsv tsvector "
    f"GENERATED ALWAYS AS (to_tsvector('simple', {_HAN.format('normalized_content')})) STORED",
    "CREATE INDEX IF NOT EXISTS ix_digitized_texts_normalized_tsv "
    "ON digitized_texts USING GIN (normalized_content_tsv)",
    "ALTER TABLE translations ADD COLUMN IF NOT EXISTS translated_content_tsv tsvector "
    f"GENERATED ALWAYS AS (to_tsvector('simple', {_HAN.format('translated_content')})) STORED",
    "CREATE INDEX IF NOT EXISTS ix_translations_translated_tsv "
    "ON translations USING GIN (translated_content_tsv)",
]

# What 007 created (and what 008 downgrades back to).
_EXPECTED_007 = [
    "ALTER TABLE digitized_texts ADD COLUMN IF NOT EXISTS normalized_content_tsv tsvector "
    "GENERATED ALWAYS AS (to_tsvector('simple', coalesce(normalized_content, ''))) STORED",
    "CREATE INDEX IF NOT EXISTS ix_digitized_texts_normalized_tsv "
    "ON digitized_texts USING GIN (normalized_content_tsv)",
    "ALTER TABLE translations ADD COLUMN IF NOT EXISTS translated_content_tsv tsvector "
    "GENERATED ALWAYS AS (to_tsvector('simple', coalesce(translated_content, ''))) STORED",
    "CREATE INDEX IF NOT EXISTS ix_translations_translated_tsv "
    "ON translations USING GIN (translated_content_tsv)",
    "DROP INDEX IF EXISTS ix_digitized_texts_fts",
]

# Plain columns the app filled from text offloaded to MinIO (Alembic 009).
_EXPECTED_OFFLOADED = [
    "ALTER TABLE digitized_texts ADD COLUMN IF NOT EXISTS normalized_offloaded_tsv tsvector",
    "CREATE INDEX IF NOT EXISTS ix_digitized_texts_normalized_offloaded_tsv "
    "ON digitized_texts USING GIN (normalized_offloaded_tsv)",
    "ALTER TABLE translations ADD COLUMN IF NOT EXISTS translated_offloaded_tsv tsvector",
    "CREATE INDEX IF NOT EXISTS ix_translations_translated_offloaded_tsv "
    "ON translations USING GIN (translated_offloaded_tsv)",
]

_DROP_DT = [
    "DROP INDEX IF EXISTS ix_digitized_texts_normalized_tsv",
    "ALTER TABLE digitized_texts DROP COLUMN IF EXISTS normalized_content_tsv",
]
_DROP_TR = [
    "DROP INDEX IF EXISTS ix_translations_translated_tsv",
    "ALTER TABLE translations DROP COLUMN IF EXISTS translated_content_tsv",
]
_DROP_OFFLOADED = [
    "DROP INDEX IF EXISTS ix_digitized_texts_normalized_offloaded_tsv",
    "ALTER TABLE digitized_texts DROP COLUMN IF EXISTS normalized_offloaded_tsv",
    "DROP INDEX IF EXISTS ix_translations_translated_offloaded_tsv",
    "ALTER TABLE translations DROP COLUMN IF EXISTS translated_offloaded_tsv",
]

_WORD = re.compile(r"[^\W_]+")


def _flat(sql) -> str:
    return " ".join(str(sql).split())


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _VERSIONS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.op = MagicMock()
    module.op.get_bind.return_value.dialect.name = "postgresql"
    return module


def _words(chunk: str) -> int:
    return len(_WORD.findall(chunk))


# ── Chunking ────────────────────────────────────────────────────────


def test_query_side_spaces_han_characters_like_the_index():
    assert space_han("基于Simulink的建模") == " 基  于 Simulink 的  建  模 "
    assert space_han("biến tần модель") == "biến tần модель"


def test_chunk_budget_stays_far_below_the_tsvector_position_caps():
    """Postgres stores at most position 16383 (every later word gets 16383) and at
    most 256 positions per word; past either a phrase can never match. A chunk
    holds at most budget + overlap words, so only a word making up over a fifth
    of a chunk loses positions."""
    assert CHUNK_WORDS + CHUNK_OVERLAP_WORDS < 16383 // 4
    assert (CHUNK_WORDS + CHUNK_OVERLAP_WORDS) / 256 < 5


def test_empty_text_has_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("  \n\n---\n\n ") == []


def test_short_text_is_one_chunk_with_han_spaced_out():
    assert chunk_text("Mô hình\n\n---\n\n建模 Simulink") == ["Mô hình --- 建 模 Simulink"]


def test_long_text_is_split_within_the_word_budget():
    total = CHUNK_WORDS * 5 // 2
    text = " ".join(f"w{i}" for i in range(total))

    chunks = chunk_text(text)

    assert len(chunks) == 3
    assert all(_words(c) <= CHUNK_WORDS + CHUNK_OVERLAP_WORDS for c in chunks)
    assert chunks[0].split()[0] == "w0" and chunks[-1].split()[-1] == f"w{total - 1}"


def test_every_han_character_counts_as_a_word():
    chunks = chunk_text("建模" * (CHUNK_WORDS * 5 // 4))

    assert len(chunks) == 3
    assert all(len(c.split()) <= CHUNK_WORDS + CHUNK_OVERLAP_WORDS for c in chunks)


def test_punctuation_does_not_count_toward_the_budget():
    text = " ".join(["---"] * 50 + ["a", "b"])

    assert chunk_text(text, budget=2, overlap=1) == [" ".join(["---"] * 50 + ["a", "b"])]


def test_a_phrase_across_a_chunk_boundary_lies_whole_in_one_chunk():
    """Chunks overlap, so any run of up to overlap + 1 words sits in some chunk:
    a phrase that crossed a page or chunk split still matches."""
    words = [f"w{i}" for i in range(100)]

    chunks = chunk_text(" ".join(words), budget=10, overlap=3)

    assert len(chunks) == 10
    for start in range(len(words) - 3):
        run = " ".join(words[start : start + 4])
        assert any(f" {run} " in f" {c} " for c in chunks), run


def test_query_pieces_space_han_and_drop_pieces_without_words():
    """'simple' gives a piece like '---' no words, and && used to ignore it."""
    assert query_pieces(" Simulink  模型 --- ") == ["Simulink", " 模  型 "]
    assert query_pieces("--- +") == []


# ── Writer ──────────────────────────────────────────────────────────


def _postgres_session():
    db = MagicMock()
    db.get_bind.return_value.dialect.name = "postgresql"
    return db


def _executed(db):
    return [(_flat(c.args[0]), c.args[1]) for c in db.execute.call_args_list]


_INSERT = (
    "INSERT INTO search_chunks (document_id, {fk}, chunk_no, tsv) VALUES "
    "(:document_id, :source_id, :chunk_no, to_tsvector('simple', CAST(:body AS text)))"
)


def test_offloaded_text_is_chunked_from_the_full_minio_text():
    db = _postgres_session()
    row = DigitizedText(
        id="DT_1", document_id="DOC_1", normalized_content=None, normalized_content_key="k/n.md"
    )

    with patch("data.search_vectors.chunk_text", return_value=["a b", "b c"]) as chunker:
        sync_search_chunks(db, row, "基于Simulink的建模")

    chunker.assert_called_once_with("基于Simulink的建模")
    db.flush.assert_called_once()
    params = {"document_id": "DOC_1", "source_id": "DT_1"}
    assert _executed(db) == [
        ("DELETE FROM search_chunks WHERE digitized_text_id = :id", {"id": "DT_1"}),
        (
            _INSERT.format(fk="digitized_text_id"),
            [{**params, "chunk_no": 0, "body": "a b"}, {**params, "chunk_no": 1, "body": "b c"}],
        ),
    ]


def test_inline_translation_is_chunked_from_its_column():
    db = _postgres_session()
    row = Translation(id="TR_1", document_id="DOC_1", translated_content="bản dịch")

    sync_search_chunks(db, row)

    assert _executed(db) == [
        ("DELETE FROM search_chunks WHERE translation_id = :id", {"id": "TR_1"}),
        (
            _INSERT.format(fk="translation_id"),
            [{"document_id": "DOC_1", "source_id": "TR_1", "chunk_no": 0, "body": "bản dịch"}],
        ),
    ]


def test_cleared_text_drops_its_chunks():
    db = _postgres_session()
    row = Translation(id="TR_1", document_id="DOC_1", translated_content=None)

    sync_search_chunks(db, row)

    assert _executed(db) == [
        ("DELETE FROM search_chunks WHERE translation_id = :id", {"id": "TR_1"})
    ]


def test_a_write_that_left_the_offloaded_text_alone_keeps_its_chunks():
    db = _postgres_session()
    row = Translation(id="TR_1", translated_content=None, translated_content_key="k")

    sync_search_chunks(db, row)

    db.execute.assert_not_called()


def test_chunk_sync_is_a_noop_off_postgres():
    db = MagicMock()
    db.get_bind.return_value.dialect.name = "sqlite"
    row = DigitizedText(id="DT_1", normalized_content=None, normalized_content_key="k")

    sync_search_chunks(db, row, "text")

    db.execute.assert_not_called()
    db.flush.assert_not_called()


# ── Schema ──────────────────────────────────────────────────────────


def test_chunks_have_a_gin_index_and_follow_their_text_on_delete():
    """No GIN pending list: queries would scan it, and while it holds the rows of a
    fresh book the planner skips the index for a seq scan detoasting every chunk."""
    table = SearchChunk.__table__
    (gin,) = [i for i in table.indexes if i.name == "ix_search_chunks_tsv"]
    assert gin.dialect_options["postgresql"]["using"] == "gin"
    assert gin.dialect_options["postgresql"]["with"] == {"fastupdate": "off"}
    assert [c.name for c in gin.columns] == ["tsv"]
    for column in ("document_id", "digitized_text_id", "translation_id"):
        (fk,) = table.c[column].foreign_keys
        assert fk.ondelete == "CASCADE"
        assert table.c[column].index


def test_orm_never_writes_the_whole_text_columns():
    assert "normalized_content_tsv" not in DigitizedText.__table__.c
    assert "translated_content_tsv" not in Translation.__table__.c
    assert "normalized_offloaded_tsv" not in DigitizedText.__table__.c
    assert "translated_offloaded_tsv" not in Translation.__table__.c


def test_startup_never_re_adds_the_whole_text_columns(tmp_path):
    """011 drops them; a restart must not bring them back."""
    manager = DatabaseManager(f"sqlite:///{tmp_path / 'x.db'}")
    manager.is_postgres = True
    manager.engine = MagicMock()
    conn = manager.engine.begin.return_value.__enter__.return_value
    insp = MagicMock()
    insp.get_table_names.return_value = ["digitized_texts", "translations"]
    insp.get_columns.return_value = []
    insp.get_indexes.return_value = []

    with (
        patch("data.database.inspect", return_value=insp),
        patch.object(manager, "_ensure_postgres_task_notify"),
    ):
        manager._migrate_schema()

    executed = [_flat(call.args[0]) for call in conn.execute.call_args_list]
    assert executed and not [sql for sql in executed if "_tsv" in sql]


# ── Migrations ──────────────────────────────────────────────────────


def test_migration_007_follows_006_and_runs_its_original_ddl():
    module = _load("007_search_tsvector_columns")

    module.upgrade()

    assert module.revision == "007_search_tsvector_columns"
    assert module.down_revision == "006_document_digest_length"
    assert [_flat(c.args[0]) for c in module.op.execute.call_args_list] == _EXPECTED_007


def test_migration_008_follows_007_and_spaces_out_han_characters():
    module = _load("008_search_han_tokens")

    module.upgrade()

    assert module.revision == "008_search_han_tokens"
    assert module.down_revision == "007_search_tsvector_columns"
    executed = [_flat(c.args[0]) for c in module.op.execute.call_args_list]
    assert executed == _DROP_DT + _EXPECTED[:2] + _DROP_TR + _EXPECTED[2:4]


def test_migration_008_downgrades_to_the_007_expression():
    module = _load("008_search_han_tokens")

    module.downgrade()

    executed = [_flat(c.args[0]) for c in module.op.execute.call_args_list]
    assert executed == _DROP_DT + _EXPECTED_007[:2] + _DROP_TR + _EXPECTED_007[2:4]


def test_migration_008_is_a_noop_off_postgres():
    module = _load("008_search_han_tokens")
    module.op.get_bind.return_value.dialect.name = "sqlite"

    module.upgrade()
    module.downgrade()

    module.op.execute.assert_not_called()


def test_migration_009_follows_008_and_adds_the_offloaded_columns():
    module = _load("009_search_offloaded_text")

    module.upgrade()

    assert module.revision == "009_search_offloaded_text"
    assert module.down_revision == "008_search_han_tokens"
    executed = [_flat(c.args[0]) for c in module.op.execute.call_args_list]
    assert executed == _EXPECTED_OFFLOADED


def test_migration_009_downgrade_drops_only_the_offloaded_columns():
    module = _load("009_search_offloaded_text")

    module.downgrade()

    executed = [_flat(c.args[0]) for c in module.op.execute.call_args_list]
    assert executed == _DROP_OFFLOADED


def test_migration_009_is_a_noop_off_postgres():
    module = _load("009_search_offloaded_text")
    module.op.get_bind.return_value.dialect.name = "sqlite"

    module.upgrade()
    module.downgrade()

    module.op.execute.assert_not_called()


def _load_011(has_table=False, dialect="postgresql"):
    module = _load("011_search_chunks")
    module.op.get_bind.return_value.dialect.name = dialect
    module.sa = MagicMock(wraps=module.sa)
    module.sa.inspect = MagicMock()
    module.sa.inspect.return_value.has_table.return_value = has_table
    return module


def test_migration_011_follows_010_creates_chunks_and_drops_the_whole_text_columns():
    module = _load_011()

    module.upgrade()

    assert module.revision == "011_search_chunks"
    assert module.down_revision == "010_translation_degraded_units"
    assert module.op.create_table.call_args.args[0] == "search_chunks"
    columns = {c.name: c for c in module.op.create_table.call_args.args[1:] if hasattr(c, "type")}
    assert set(columns) == {
        "id",
        "document_id",
        "digitized_text_id",
        "translation_id",
        "chunk_no",
        "tsv",
    }
    indexes = {c.args[0]: c for c in module.op.create_index.call_args_list}
    assert indexes["ix_search_chunks_tsv"].args[1:] == ("search_chunks", ["tsv"])
    assert indexes["ix_search_chunks_tsv"].kwargs == {
        "postgresql_using": "gin",
        "postgresql_with": {"fastupdate": "off"},
    }
    executed = [_flat(c.args[0]) for c in module.op.execute.call_args_list]
    assert executed == _DROP_DT + _DROP_TR + _DROP_OFFLOADED


def test_migration_011_keeps_a_chunk_table_created_at_startup():
    module = _load_011(has_table=True)

    module.upgrade()

    module.op.create_table.assert_not_called()
    module.op.create_index.assert_not_called()


def test_migration_011_downgrade_restores_the_whole_text_columns():
    module = _load_011()

    module.downgrade()

    executed = [_flat(c.args[0]) for c in module.op.execute.call_args_list]
    assert executed == _EXPECTED + _EXPECTED_OFFLOADED
    module.op.drop_table.assert_called_once_with("search_chunks")


def test_migration_011_only_creates_the_table_off_postgres():
    module = _load_011(dialect="sqlite")

    module.upgrade()
    module.downgrade()

    module.op.create_table.assert_called_once()
    module.op.execute.assert_not_called()
