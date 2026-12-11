"""Stored tsvector columns behind word search (startup ensure + Alembic 007/008/009)."""

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

from data.database import _SEARCH_VECTOR_DDL, DatabaseManager
from data.db_models import DigitizedText, Translation
from data.search_vectors import space_han, sync_offloaded_vector

_VERSIONS = Path(__file__).resolve().parents[3] / "alembic" / "versions"

_HAN = "regexp_replace(coalesce({}, ''), '([㐀-䶿一-鿿豈-﫿])', ' \\1 ', 'g')"

_EXPECTED = [
    "ALTER TABLE digitized_texts ADD COLUMN IF NOT EXISTS normalized_content_tsv tsvector "
    f"GENERATED ALWAYS AS (to_tsvector('simple', {_HAN.format('normalized_content')})) STORED",
    "CREATE INDEX IF NOT EXISTS ix_digitized_texts_normalized_tsv "
    "ON digitized_texts USING GIN (normalized_content_tsv)",
    "ALTER TABLE translations ADD COLUMN IF NOT EXISTS translated_content_tsv tsvector "
    f"GENERATED ALWAYS AS (to_tsvector('simple', {_HAN.format('translated_content')})) STORED",
    "CREATE INDEX IF NOT EXISTS ix_translations_translated_tsv "
    "ON translations USING GIN (translated_content_tsv)",
    "DROP INDEX IF EXISTS ix_digitized_texts_fts",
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

# Plain columns the app fills from text offloaded to MinIO (Alembic 009).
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

# information_schema.columns.generation_expression as Postgres 16 deparses 007's.
_OLD_GENERATED = "to_tsvector('simple'::regconfig, COALESCE(normalized_content, ''::text))"
_NEW_GENERATED = (
    "to_tsvector('simple'::regconfig, regexp_replace(COALESCE(normalized_content, ''::text), "
    "'([㐀-䶿一-鿿豈-﫿])'::text, ' \\1 '::text, 'g'::text))"
)


def _flat(sql) -> str:
    return " ".join(str(sql).split())


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _VERSIONS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.op = MagicMock()
    module.op.get_bind.return_value.dialect.name = "postgresql"
    return module


def _ensure(tmp_path, generated):
    """Run the startup ensure against a mocked Postgres whose columns hold *generated*."""
    manager = DatabaseManager(f"sqlite:///{tmp_path / 'x.db'}")
    manager.is_postgres = True
    manager.engine = MagicMock()
    conn = manager.engine.begin.return_value.__enter__.return_value
    conn.execute.return_value.scalar.side_effect = list(generated)

    manager._ensure_postgres_fts()

    executed = [_flat(call.args[0]) for call in conn.execute.call_args_list]
    return [sql for sql in executed if not sql.startswith("SELECT")]


def test_index_expression_spaces_out_every_han_character():
    assert list(_SEARCH_VECTOR_DDL) == _EXPECTED


def test_query_side_spaces_han_characters_like_the_index():
    assert space_han("基于Simulink的建模") == " 基  于 Simulink 的  建  模 "
    assert space_han("biến tần модель") == "biến tần модель"


def test_startup_ensure_adds_generated_columns_and_gin_indexes(tmp_path):
    assert _ensure(tmp_path, [None, None]) == _EXPECTED + _EXPECTED_OFFLOADED


def test_startup_ensure_replaces_the_old_expression(tmp_path):
    """Postgres cannot ALTER a generated expression: drop + re-add, once."""
    old_tr = _OLD_GENERATED.replace("normalized", "translated")
    assert _ensure(tmp_path, [_OLD_GENERATED, old_tr]) == (
        _DROP_DT + _DROP_TR + _EXPECTED + _EXPECTED_OFFLOADED
    )


def test_startup_ensure_keeps_a_current_column(tmp_path):
    new_tr = _NEW_GENERATED.replace("normalized", "translated")
    assert _ensure(tmp_path, [_NEW_GENERATED, new_tr]) == _EXPECTED + _EXPECTED_OFFLOADED


def test_startup_ensure_is_a_noop_off_postgres(tmp_path):
    manager = DatabaseManager(f"sqlite:///{tmp_path / 'x.db'}")
    manager.engine = MagicMock()
    manager._ensure_postgres_fts()
    manager.engine.begin.assert_not_called()


def test_migration_007_follows_006_and_runs_its_original_ddl():
    module = _load("007_search_tsvector_columns")

    module.upgrade()

    assert module.revision == "007_search_tsvector_columns"
    assert module.down_revision == "006_document_digest_length"
    assert [_flat(c.args[0]) for c in module.op.execute.call_args_list] == _EXPECTED_007


def test_migration_008_follows_007_and_runs_the_startup_ddl():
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


def test_orm_never_writes_the_generated_columns():
    """Server-generated columns stay unmapped, so ORM inserts/updates never name them."""
    assert "normalized_content_tsv" not in DigitizedText.__table__.c
    assert "translated_content_tsv" not in Translation.__table__.c
    assert "normalized_offloaded_tsv" not in DigitizedText.__table__.c
    assert "translated_offloaded_tsv" not in Translation.__table__.c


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
    assert executed == [
        "DROP INDEX IF EXISTS ix_digitized_texts_normalized_offloaded_tsv",
        "ALTER TABLE digitized_texts DROP COLUMN IF EXISTS normalized_offloaded_tsv",
        "DROP INDEX IF EXISTS ix_translations_translated_offloaded_tsv",
        "ALTER TABLE translations DROP COLUMN IF EXISTS translated_offloaded_tsv",
    ]


def test_migration_009_is_a_noop_off_postgres():
    module = _load("009_search_offloaded_text")
    module.op.get_bind.return_value.dialect.name = "sqlite"

    module.upgrade()
    module.downgrade()

    module.op.execute.assert_not_called()


def _postgres_session():
    db = MagicMock()
    db.get_bind.return_value.dialect.name = "postgresql"
    return db


def _executed(db):
    return [(_flat(c.args[0]), c.args[1]) for c in db.execute.call_args_list]


def test_offloaded_text_gets_the_generated_column_expression():
    """Same words as an inline row would get: the generated expression, fed the
    full MinIO text instead of the (NULL) inline column."""
    db = _postgres_session()
    row = DigitizedText(id="DT_1", normalized_content=None, normalized_content_key="k/n.md")

    sync_offloaded_vector(db, row, "基于Simulink的建模")

    db.flush.assert_called_once()
    expression = _HAN.format("CAST(:body AS text)")
    assert _executed(db) == [
        (
            "UPDATE digitized_texts SET normalized_offloaded_tsv = "
            f"to_tsvector('simple', {expression}) WHERE id = :id",
            {"body": "基于Simulink的建模", "id": "DT_1"},
        )
    ]


def test_inline_text_clears_the_offloaded_vector():
    """Inline text is what readers get and the generated column indexes it."""
    db = _postgres_session()
    row = Translation(id="TR_1", translated_content="bản dịch", translated_content_key="k")

    sync_offloaded_vector(db, row)

    assert _executed(db) == [
        ("UPDATE translations SET translated_offloaded_tsv = NULL WHERE id = :id", {"id": "TR_1"})
    ]


def test_a_write_that_left_the_offloaded_text_alone_keeps_its_vector():
    db = _postgres_session()
    row = Translation(id="TR_1", translated_content=None, translated_content_key="k")

    sync_offloaded_vector(db, row)

    db.execute.assert_not_called()


def test_offloaded_vector_is_a_noop_off_postgres():
    db = MagicMock()
    db.get_bind.return_value.dialect.name = "sqlite"
    row = DigitizedText(id="DT_1", normalized_content=None, normalized_content_key="k")

    sync_offloaded_vector(db, row, "text")

    db.execute.assert_not_called()
    db.flush.assert_not_called()
