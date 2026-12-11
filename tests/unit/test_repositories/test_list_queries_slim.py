"""List queries must not drag multi-MB blob columns along.

A translation row holds 1–3.5 MB inline (``translated_content`` /
``translated_elements``) and a document up to 40 KB of ``termbase``; the list
endpoints show none of it.
"""

import importlib
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from unittest.mock import MagicMock

from sqlalchemy import event

from data.db_models import DigitizedText, Document, Task, Translation
from data.repositories.document_repo import DocumentRepository
from data.repositories.translation_repo import TranslationRepository

documents_router = importlib.import_module("serving.routers.documents_router")


@contextmanager
def _captured_selects(session):
    statements: list[str] = []

    def _record(_conn, _cursor, statement, _params, _context, _many):
        # A count() wraps the full column list in a subquery it never reads.
        if statement.lstrip().upper().startswith("SELECT") and "count(" not in statement:
            statements.append(statement)

    engine = session.get_bind()
    event.listen(engine, "before_cursor_execute", _record)
    try:
        yield statements
    finally:
        event.remove(engine, "before_cursor_execute", _record)


def _uid(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _document(session, owner: str, **extra) -> Document:
    doc = Document(
        id=_uid("DOC"),
        user_id=owner,
        title="Slim",
        processing_status="EXTRACTED",
        termbase={"term": {"vi": "thuật ngữ", "en": "term"}},
        domain_profile={"field": "x"},
        quality_report={"warnings": ["w"]},
        bibliographic_metadata={"title_display": "Sách hay"},
        **extra,
    )
    session.add(doc)
    session.flush()
    return doc


class TestTranslationList:
    def test_list_leaves_the_translated_blobs_unloaded(self, test_db_session):
        doc = _document(test_db_session, _uid("USR"))
        test_db_session.add(
            Translation(
                document_id=doc.id,
                target_language="vi",
                translated_content="x" * 1000,
                translated_elements="[]",
                translation_mode="element_based",
                status="COMPLETED",
            )
        )
        test_db_session.flush()
        test_db_session.expunge_all()

        with _captured_selects(test_db_session) as selects:
            rows = TranslationRepository(test_db_session).list(doc.id)

        assert [r.status for r in rows] == ["COMPLETED"]
        assert rows[0].translation_mode == "element_based"
        assert len(selects) == 1
        assert "translations.translated_content AS" not in selects[0]
        assert "translations.translated_elements AS" not in selects[0]

    def test_a_listed_row_still_reads_its_content_on_demand(self, test_db_session):
        doc = _document(test_db_session, _uid("USR"))
        test_db_session.add(
            Translation(document_id=doc.id, target_language="en", translated_content="hello")
        )
        test_db_session.flush()
        test_db_session.expunge_all()

        (row,) = TranslationRepository(test_db_session).list(doc.id)
        assert row.translated_content == "hello"


class TestDocumentsList:
    def _user(self, uid: str, role: str = "MEMBER"):
        user = MagicMock()
        user.id, user.role, user.group = uid, role, "TEACHER"
        return user

    def test_list_leaves_termbase_and_task_estimator_state_unloaded(self, test_db_session):
        owner = _uid("USR")
        doc = _document(test_db_session, owner)
        now = datetime(2026, 1, 1)
        test_db_session.add_all(
            [
                Task(
                    id=_uid("TASK"),
                    document_id=doc.id,
                    task_type="EXTRACT",
                    status="FAILED",
                    created_at=now,
                    eta_estimator_state={"big": "x" * 100},
                ),
                Task(
                    id=_uid("TASK"),
                    document_id=doc.id,
                    task_type="EXTRACT",
                    status="COMPLETED",
                    created_at=now + timedelta(minutes=1),
                ),
                Task(
                    id=_uid("TASK"),
                    document_id=doc.id,
                    task_type="EXTRACT",
                    status="CANCELLED",
                    created_at=now + timedelta(minutes=2),
                ),
                Task(
                    id=_uid("TASK"),
                    document_id=doc.id,
                    task_type="TRANSLATE",
                    status="RUNNING",
                    created_at=now,
                ),
            ]
        )
        test_db_session.flush()
        test_db_session.expunge_all()

        with _captured_selects(test_db_session) as selects:
            resp = documents_router.list_documents(
                page=1,
                limit=50,
                review_status=None,
                sync_status=None,
                db=test_db_session,
                user=self._user(owner),
            )

        (item,) = resp.items
        assert item.display_title == "Sách hay"
        # Latest non-cancelled status per task type, as before.
        assert item.task_summary == {"EXTRACT": "COMPLETED", "TRANSLATE": "RUNNING"}
        joined = "\n".join(selects)
        for heavy in (
            "documents.termbase AS",
            "documents.domain_profile AS",
            "documents.quality_report AS",
            "tasks.eta_estimator_state AS",
            "tasks.result AS",
        ):
            assert heavy not in joined, heavy

    def test_a_listed_document_still_reads_its_termbase_on_demand(self, test_db_session):
        owner = _uid("USR")
        _document(test_db_session, owner)
        test_db_session.expunge_all()

        (doc,) = DocumentRepository(test_db_session).list_for_user(owner)
        assert doc.termbase == {"term": {"vi": "thuật ngữ", "en": "term"}}


class TestPreviewGets:
    """A page preview fetches the row's version stamp, not its blobs."""

    def _translation(self, session) -> Translation:
        doc = _document(session, _uid("USR"))
        row = Translation(
            id=_uid("TR"),
            document_id=doc.id,
            target_language="vi",
            translated_content="x" * 1000,
            translated_elements="[]",
            translation_mode="block_based",
            status="COMPLETED",
        )
        session.add(row)
        session.flush()
        session.expunge_all()
        return row

    def test_translation_get_without_blobs(self, test_db_session):
        row = self._translation(test_db_session)
        with _captured_selects(test_db_session) as selects:
            got = TranslationRepository(test_db_session).get(
                row.id, row.document_id, load_blobs=False
            )
        assert got.updated_at is not None and got.translation_mode == "block_based"
        assert len(selects) == 1
        assert "translations.translated_content AS" not in selects[0]
        assert "translations.translated_elements AS" not in selects[0]
        # Still readable on demand.
        assert got.translated_content == "x" * 1000

    def test_translation_get_loads_blobs_by_default(self, test_db_session):
        row = self._translation(test_db_session)
        with _captured_selects(test_db_session) as selects:
            TranslationRepository(test_db_session).get(row.id, row.document_id)
        assert "translations.translated_content AS" in selects[0]

    def test_digitized_text_without_blobs(self, test_db_session):
        doc = _document(test_db_session, _uid("USR"))
        test_db_session.add(
            DigitizedText(
                id=_uid("DT"),
                document_id=doc.id,
                ocr_content="o" * 500,
                normalized_content="n" * 500,
            )
        )
        test_db_session.flush()
        test_db_session.expunge_all()

        repo = DocumentRepository(test_db_session)
        with _captured_selects(test_db_session) as selects:
            dt = repo.get_digitized_text(doc.id, load_blobs=False)
        assert dt.updated_at is not None
        assert "digitized_texts.ocr_content AS" not in selects[0]
        assert "digitized_texts.normalized_content AS" not in selects[0]
        assert dt.normalized_content == "n" * 500

        test_db_session.expunge_all()
        with _captured_selects(test_db_session) as selects:
            repo.get_digitized_text(doc.id)
        assert "digitized_texts.normalized_content AS" in selects[0]
