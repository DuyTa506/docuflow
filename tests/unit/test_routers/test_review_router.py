"""HTTP surface for document approval, library sync and digest edits."""

from unittest.mock import patch

VIEW = {
    "document_id": "DOC_001",
    "review_status": "APPROVED",
    "reviewed_by": "USR_001",
    "reviewed_at": "2026-12-02T10:00:00",
    "library_record_id": None,
    "sync_status": "NOT_SYNCED",
    "synced_at": None,
}


def test_get_review_status(client):
    resp = client.get("/api/v2/documents/DOC_001/review")
    assert resp.status_code == 200
    assert resp.json()["review_status"] == "PENDING"
    assert resp.json()["sync_status"] == "NOT_SYNCED"


def test_approve(reviewer_client):
    with (
        patch("serving.routers.review_router.review.set_approved", return_value=VIEW) as setter,
        patch("serving.routers.review_router.export_service"),
    ):
        resp = reviewer_client.put("/api/v2/documents/DOC_001/review", json={"approved": True})
    assert resp.status_code == 200
    assert resp.json()["review_status"] == "APPROVED"
    assert setter.call_args.kwargs["approved"] is True


def test_approve_refused_is_409(reviewer_client):
    from services.document_review_service import ReviewRefused

    with patch(
        "serving.routers.review_router.review.set_approved",
        side_effect=ReviewRefused("OCR chưa xong"),
    ):
        resp = reviewer_client.put("/api/v2/documents/DOC_001/review", json={"approved": True})
    assert resp.status_code == 409
    assert "OCR" in resp.json()["detail"]


def test_approve_needs_a_boolean(reviewer_client):
    resp = reviewer_client.put("/api/v2/documents/DOC_001/review", json={"approved": "yes please"})
    assert resp.status_code == 422


def test_review_of_unknown_document_is_404(client):
    assert client.get("/api/v2/documents/DOC_999/review").status_code == 404


def test_library_sync_of_unapproved_document_is_409(reviewer_client):
    resp = reviewer_client.post("/api/v2/documents/DOC_001/library-sync")
    assert resp.status_code == 409


def test_patch_digest_returns_the_new_digest(client):
    with (
        patch("serving.routers.digest_router.apply_digest_edit") as edit,
        patch("serving.routers.digest_router._digest_svc") as svc,
        patch("serving.routers.digest_router.digest_to_dict", return_value={"abstract": "mới"}),
        patch("serving.routers.digest_router.export_service") as exports,
    ):
        resp = client.patch("/api/v2/documents/DOC_001/digest", json={"abstract": "mới"})
    assert resp.status_code == 200
    assert resp.json() == {"abstract": "mới"}
    assert edit.call_args.args[2] == {"abstract": "mới"}
    exports.invalidate_digest_export.assert_called_once_with("DOC_001")


def test_patch_digest_bad_field_is_400(client):
    from services.digest_edit_service import DigestEditRefused

    with patch(
        "serving.routers.digest_router.apply_digest_edit",
        side_effect=DigestEditRefused("nonsense: unknown field"),
    ):
        resp = client.patch("/api/v2/documents/DOC_001/digest", json={"nonsense": 1})
    assert resp.status_code == 400
    assert "nonsense" in resp.json()["detail"]
