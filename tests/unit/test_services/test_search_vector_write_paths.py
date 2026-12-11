"""Write paths keep the offloaded-text search vector current.

Large texts are offloaded to MinIO and their inline column is NULL, so the
generated tsvector column is empty for them. The app writes their words into
``*_offloaded_tsv`` (data/search_vectors.sync_offloaded_vector) wherever the
text is (re)written.
"""

from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

from data.db_models import DigitizedText, Document, Page, Translation, User
from services.document_service import DocumentService
from services.translation_service import TranslationService


def _db_manager(session):
    @contextmanager
    def _session():
        yield session
        session.flush()

    dbm = MagicMock()
    dbm.session.side_effect = _session
    return dbm


def _seed(session, doc_id, fmt):
    session.add(User(id=f"USR_{doc_id}", username=doc_id, email=f"{doc_id}@x", password_hash="x"))
    session.add(Document(id=doc_id, user_id=f"USR_{doc_id}", title="t", format=fmt))
    session.flush()


async def test_extraction_writes_the_offloaded_vector_from_the_normalized_text(
    test_db_session,
):
    _seed(test_db_session, "DOC_W1", "docx")
    test_db_session.add(
        Page(id="PG_W1", document_id="DOC_W1", page_number=1, markdown_content="Mô hình建模")
    )
    test_db_session.flush()

    def _offload(doc_id, *, field, content):
        return None, f"documents/{doc_id}/{field}.md"

    with (
        patch("services.extractors.docx_extractor.DocxExtractor") as extractor,
        patch("utils.content_storage.maybe_offload_text", side_effect=_offload),
        patch("services.document_service.settings.stage_rerun_use_temporal", True),
        patch("services.stage_dispatch.submit_stage", new_callable=AsyncMock),
        patch("services.document_service.sync_offloaded_vector") as sync,
    ):
        extractor.return_value.extract.return_value = []
        await DocumentService()._run_extraction_body(
            "DOC_W1",
            file_path="f.docx",
            fmt="docx",
            total_pages=1,
            task_id=None,
            db_manager=_db_manager(test_db_session),
        )

    dt = test_db_session.query(DigitizedText).filter_by(document_id="DOC_W1").one()
    assert dt.normalized_content is None
    assert dt.normalized_content_key == "documents/DOC_W1/normalized.md"
    sync.assert_called_once()
    session, row, text = sync.call_args.args
    assert (session, row) == (test_db_session, dt)
    assert "建模" in text


async def test_finished_translation_resyncs_the_offloaded_vector(test_db_session):
    _seed(test_db_session, "DOC_W2", "image")
    test_db_session.add(
        DigitizedText(id="DT_W2", document_id="DOC_W2", normalized_content="Văn bản nguồn")
    )
    test_db_session.add(Translation(id="TR_W2", document_id="DOC_W2", target_language="vi"))
    test_db_session.flush()

    svc = TranslationService()
    with (
        patch(
            "services.translation_service.get_db_manager",
            return_value=_db_manager(test_db_session),
        ),
        patch.object(svc, "_wait_for_digitized_text", new_callable=AsyncMock),
        patch.object(svc, "_progress"),
        patch.object(
            svc,
            "_translate_pdf_elements_or_flat",
            new_callable=AsyncMock,
            return_value={"translated_content": "Bản dịch", "translation_mode": "flat"},
        ),
        patch("api.dependencies.get_llm_client"),
        patch("core.pageindex.enrichment.translator.StructuredTranslator") as translator,
        patch("services.object_storage.get_object_storage"),
        patch("services.translation_service.sync_offloaded_vector") as sync,
    ):
        translator.return_value.configure_mock(
            degraded_units=[], term_repairs=[], **{"degraded_report.return_value": None}
        )
        await svc._run_translation("DOC_W2", "vi", translation_id="TR_W2")

    row = test_db_session.get(Translation, "TR_W2")
    assert row.translated_content == "Bản dịch"
    sync.assert_called_once_with(test_db_session, row)
