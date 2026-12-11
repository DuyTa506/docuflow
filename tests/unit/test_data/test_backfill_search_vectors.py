"""scripts/backfill_search_vectors.py rebuilds the search chunks of every content and
translation text, inline or in MinIO; dry-run by default, idempotent on --apply."""

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from data.db_models import Base, DigitizedText, Document, Translation, User

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "backfill_search_vectors.py"


@pytest.fixture
def test_db_session():
    """A private database: the backfill counts every row, so rows other tests
    committed to the shared session engine must not be visible here."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()
    engine.dispose()


def _load():
    spec = importlib.util.spec_from_file_location("backfill_search_vectors", _SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seed(session):
    session.add(User(id="USR_B1", username="b1", email="b1@x", password_hash="x"))
    for doc_id in ("DOC_B1", "DOC_B2", "DOC_B3"):
        session.add(Document(id=doc_id, user_id="USR_B1", title=doc_id, format="pdf"))
    session.add(
        DigitizedText(id="DT_B1", document_id="DOC_B1", normalized_content_key="k/dt_b1.md")
    )
    session.add(DigitizedText(id="DT_B2", document_id="DOC_B2", normalized_content="inline"))
    session.add(
        Translation(
            id="TR_B1", document_id="DOC_B1", target_language="vi", translated_content_key="k/tr.md"
        )
    )
    session.add(Translation(id="TR_B2", document_id="DOC_B2", target_language="vi"))
    session.add(
        DigitizedText(id="DT_B3", document_id="DOC_B3", normalized_content_key="k/missing.md")
    )
    session.flush()


_MINIO = {"k/dt_b1.md": "建模与仿真", "k/tr.md": "Mô hình hóa"}


def _run(session, apply):
    module = _load()
    with (
        patch.object(module, "sync_search_chunks") as sync,
        patch.object(
            module,
            "read_text_field",
            side_effect=lambda inline, key: inline or _MINIO.get(key, ""),
        ),
    ):
        counts = module.backfill(session, apply=apply)
    return counts, sync


def test_dry_run_reads_but_writes_nothing(test_db_session):
    _seed(test_db_session)

    counts, sync = _run(test_db_session, apply=False)

    sync.assert_not_called()
    assert counts == {"texts": 5, "chunks": 3, "written": 0, "missing": 1}


def test_apply_chunks_every_text_inline_or_in_minio(test_db_session):
    _seed(test_db_session)

    counts, sync = _run(test_db_session, apply=True)

    written = {(c.args[1].id, c.args[2]) for c in sync.call_args_list}
    assert written == {("DT_B1", "建模与仿真"), ("DT_B2", "inline"), ("TR_B1", "Mô hình hóa")}
    assert all(c.args[0] is test_db_session for c in sync.call_args_list)
    assert counts == {"texts": 5, "chunks": 3, "written": 3, "missing": 1}


def test_apply_twice_writes_the_same_chunks(test_db_session):
    _seed(test_db_session)

    _first, sync1 = _run(test_db_session, apply=True)
    _second, sync2 = _run(test_db_session, apply=True)

    assert [c.args[1:] for c in sync1.call_args_list] == [c.args[1:] for c in sync2.call_args_list]
