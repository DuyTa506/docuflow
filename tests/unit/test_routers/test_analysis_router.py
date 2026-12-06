"""POST /analysis must refuse documents whose OCR hasn't completed.

The upload flow only auto-triggers OCR; digest/translation are manual and
only valid once extraction is done. The UI disables those buttons, but the
API is the enforcement point — a premature call previously started a
workflow that sat in a wait-gate showing RUNNING, which read as a stuck
pipeline (transformer-evolution-vi.pdf incident).
"""

from unittest.mock import AsyncMock, MagicMock, patch


def _doc(status):
    d = MagicMock()
    d.id = "DOC_001"
    d.processing_status = status
    return d


class TestStartAnalysisExtractionPrecondition:
    def test_rejected_with_409_before_extraction(self, client):
        with patch(
            "serving.routers.analysis_router.get_authorized_document",
            return_value=_doc("EXTRACT_IN_PROGRESS"),
        ):
            resp = client.post("/api/v2/documents/DOC_001/analysis")
        assert resp.status_code == 409
        assert "OCR" in resp.json()["detail"]

    def test_starts_when_extracted(self, client):
        with (
            patch(
                "serving.routers.analysis_router.get_authorized_document",
                return_value=_doc("EXTRACTED"),
            ),
            patch(
                "serving.routers.analysis_router.submit_digest",
                new=AsyncMock(return_value=("wf-1", "TASK_1", False)),
            ),
        ):
            resp = client.post("/api/v2/documents/DOC_001/analysis")
        assert resp.status_code == 200
        assert resp.json()["task_id"] == "TASK_1"


# The digest length (short / concise / detailed) is stored on the document when
# the digest starts; see tests/unit/test_services/test_digest_length.py.
def _doc_with_length(status="EXTRACTED"):
    d = MagicMock()
    d.id = "DOC_001"
    d.processing_status = status
    d.digest_length = None
    return d


class TestStartingTheDigest:
    def _post(self, client, doc, **kw):
        with (
            patch("serving.routers.analysis_router.get_authorized_document", return_value=doc),
            patch(
                "serving.routers.analysis_router.submit_digest",
                new=AsyncMock(return_value=("wf-1", "TASK_1", False)),
            ),
        ):
            return client.post("/api/v2/documents/DOC_001/analysis", **kw)

    def test_the_chosen_length_is_stored_on_the_document(self, client):
        doc = _doc_with_length()

        resp = self._post(client, doc, json={"length": "detailed"})

        assert resp.status_code == 200
        assert doc.digest_length == "detailed"

    def test_no_body_keeps_the_documents_length(self, client):
        doc = _doc_with_length()
        doc.digest_length = "short"

        assert self._post(client, doc).status_code == 200
        assert doc.digest_length == "short"

    def test_an_unknown_length_is_rejected(self, client):
        assert self._post(client, _doc_with_length(), json={"length": "huge"}).status_code == 422
