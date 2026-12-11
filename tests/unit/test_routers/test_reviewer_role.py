"""The "Hiệu đính, phê duyệt" (REVIEWER) role over HTTP.

A reviewer opens library documents and downloads every result, edits only the
digest, and is the one (with ADMIN) who approves and pushes to the library. They
cannot upload, run a stage, or replace OCR / translation text.
"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from api.dependencies import get_authorized_document, get_current_user, get_db, reviewer_write_guard
from serving.workflow_api import app

from .conftest import _make_user


@pytest.fixture
def reviewer_user():
    return _make_user(role="REVIEWER", group="LIBRARY", uid="USR_003")


@pytest.fixture
def reviewer_client(mock_db, reviewer_user):
    app.dependency_overrides[get_current_user] = lambda: reviewer_user
    app.dependency_overrides[get_db] = lambda: mock_db
    yield TestClient(app, raise_server_exceptions=True)
    app.dependency_overrides.clear()


class TestReviewerWriteGuard:
    def test_every_document_route_carries_the_guard(self):
        """A new document router included without the guard would let reviewers write.

        Checked by calling each route, not by reading ``app.routes``: FastAPI 0.16x
        keeps an included router wrapped instead of copying its routes onto the app.
        """
        import re

        def leaf_routes(routes):
            for r in routes:
                inner = getattr(r, "original_router", None)  # FastAPI >= 0.16x wrapper
                if inner is not None:
                    yield from leaf_routes(inner.routes)
                else:
                    yield r

        routes = [
            r
            for r in leaf_routes(app.routes)
            if getattr(r, "path", "").startswith("/api/v2/documents")
            and getattr(r, "methods", None)
        ]
        assert routes

        def teapot():
            raise HTTPException(status_code=418, detail="guard ran")

        app.dependency_overrides[reviewer_write_guard] = teapot
        try:
            client = TestClient(app, raise_server_exceptions=False)
            for route in routes:
                url = re.sub(r"\{[^}]+\}", "X1", route.path)
                method = sorted(route.methods - {"HEAD"})[0]
                resp = client.request(method, url)
                assert resp.status_code == 418, f"{method} {route.path}"
        finally:
            app.dependency_overrides.clear()

    @pytest.mark.parametrize(
        "method,url",
        [
            ("post", "/api/v2/documents/DOC_001/extract"),
            ("delete", "/api/v2/documents/DOC_001/extract"),
            ("post", "/api/v2/documents/DOC_001/translations"),
            ("post", "/api/v2/documents/DOC_001/analysis"),
            ("post", "/api/v2/documents/DOC_001/keywords"),
            ("post", "/api/v2/documents/DOC_001/main-content"),
            ("delete", "/api/v2/documents/DOC_001"),
        ],
    )
    def test_reviewer_cannot_run_or_delete(self, reviewer_client, method, url):
        resp = getattr(reviewer_client, method)(url)
        assert resp.status_code == 403

    def test_reviewer_cannot_upload(self, reviewer_client):
        resp = reviewer_client.post(
            "/api/v2/documents/upload", files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")}
        )
        assert resp.status_code == 403

    def test_reviewer_cannot_replace_ocr_text(self, reviewer_client):
        resp = reviewer_client.post(
            "/api/v2/documents/DOC_001/text/upload",
            files={"file": ("a.docx", b"x", "application/octet-stream")},
        )
        assert resp.status_code == 403

    def test_reviewer_can_edit_the_digest(self, reviewer_client):
        with (
            patch("serving.routers.digest_router.apply_digest_edit"),
            patch("serving.routers.digest_router._digest_svc"),
            patch("serving.routers.digest_router.digest_to_dict", return_value={"abstract": "mới"}),
            patch("serving.routers.digest_router.export_service"),
        ):
            resp = reviewer_client.patch(
                "/api/v2/documents/DOC_001/digest", json={"abstract": "mới"}
            )
        assert resp.status_code == 200

    def test_reviewer_can_read_the_digest(self, reviewer_client):
        with (
            patch("serving.routers.digest_router._digest_svc"),
            patch("serving.routers.digest_router.digest_to_dict", return_value={"abstract": "a"}),
        ):
            resp = reviewer_client.post("/api/v2/documents/DOC_001/digest")
        assert resp.status_code == 200

    def test_member_writes_are_not_affected(self, client):
        from unittest.mock import AsyncMock

        with patch("serving.routers.documents_router._doc_svc") as svc:
            svc.submit_extraction_async = AsyncMock(return_value=("EXTRACT_007", False))
            resp = client.post("/api/v2/documents/DOC_001/extract")
        assert resp.status_code == 200


class TestApprovalAndSync:
    VIEW = {"document_id": "DOC_001", "review_status": "APPROVED"}

    def test_member_owner_cannot_approve(self, client):
        resp = client.put("/api/v2/documents/DOC_001/review", json={"approved": True})
        assert resp.status_code == 403

    def test_member_owner_cannot_sync(self, client):
        assert client.post("/api/v2/documents/DOC_001/library-sync").status_code == 403

    def test_reviewer_approves(self, reviewer_client):
        with (
            patch("serving.routers.review_router.review.set_approved", return_value=self.VIEW),
            patch("serving.routers.review_router.export_service") as exports,
        ):
            resp = reviewer_client.put("/api/v2/documents/DOC_001/review", json={"approved": True})
        assert resp.status_code == 200
        # The digest's admin block is derived from the approval: the cached export is stale.
        exports.invalidate_digest_export.assert_called_once_with("DOC_001")

    def test_admin_approves(self, admin_client):
        with (
            patch("serving.routers.review_router.review.set_approved", return_value=self.VIEW),
            patch("serving.routers.review_router.export_service"),
        ):
            resp = admin_client.put("/api/v2/documents/DOC_001/review", json={"approved": False})
        assert resp.status_code == 200

    def test_reviewer_reaches_the_sync_preconditions(self, reviewer_client):
        # Unapproved: the existing precondition answers, not the role check.
        assert reviewer_client.post("/api/v2/documents/DOC_001/library-sync").status_code == 409


class TestAuthorizedDocument:
    """`get_authorized_document` itself, not the router-test stand-in."""

    def _doc(self, owner_group, owner_id="USR_OWNER"):
        doc = MagicMock()
        doc.user_id = owner_id
        doc.user.group = owner_group
        return doc

    def _call(self, user, doc):
        with patch("data.repositories.DocumentRepository") as repo:
            repo.return_value.get.return_value = doc
            return get_authorized_document("DOC_001", user, MagicMock())

    def test_reviewer_opens_a_library_document(self):
        reviewer = _make_user(role="REVIEWER", group="LIBRARY", uid="USR_003")
        doc = self._doc("LIBRARY")
        assert self._call(reviewer, doc) is doc

    def test_reviewer_never_opens_a_teacher_document(self):
        reviewer = _make_user(role="REVIEWER", group="LIBRARY", uid="USR_003")
        with pytest.raises(HTTPException) as exc:
            self._call(reviewer, self._doc("TEACHER"))
        assert exc.value.status_code == 404

    def test_member_still_limited_to_own(self):
        member = _make_user()
        with pytest.raises(HTTPException):
            self._call(member, self._doc("LIBRARY"))
        assert self._call(member, self._doc("TEACHER", owner_id="USR_001"))


class TestReviewerListing:
    def test_reviewer_list_uses_the_library_scope(self, reviewer_client):
        with patch("serving.routers.documents_router.DocumentRepository") as MockRepo:
            MockRepo.return_value.list.return_value = []
            MockRepo.return_value.count.return_value = 0
            resp = reviewer_client.get("/api/v2/documents?review_status=PENDING")
        assert resp.status_code == 200
        kwargs = MockRepo.return_value.list.call_args.kwargs
        assert kwargs["where"] is not None
        assert kwargs["review_status"] == "PENDING"
        MockRepo.return_value.list_for_user.assert_not_called()


class TestSetRole:
    def _target(self, role="MEMBER", group="LIBRARY"):
        return _make_user(role=role, group=group, uid="USR_010")

    def test_admin_grants_reviewer(self, admin_client):
        with patch("serving.routers.auth_router._auth") as auth:
            auth.set_role.return_value = self._target(role="REVIEWER")
            resp = admin_client.put("/api/v2/auth/users/USR_010/role", json={"role": "REVIEWER"})
        assert resp.status_code == 200
        assert resp.json()["role"] == "REVIEWER"
        args = auth.set_role.call_args
        assert args.args[1:] == ("USR_010", "REVIEWER")
        assert args.kwargs["requesting_user_id"] == "USR_002"

    def test_refusal_is_400(self, admin_client):
        with patch("serving.routers.auth_router._auth") as auth:
            auth.set_role.side_effect = ValueError("REVIEWER requires the LIBRARY group")
            resp = admin_client.put("/api/v2/auth/users/USR_010/role", json={"role": "REVIEWER"})
        assert resp.status_code == 400

    def test_unknown_user_is_404(self, admin_client):
        with patch("serving.routers.auth_router._auth") as auth:
            auth.set_role.side_effect = ValueError("User not found")
            resp = admin_client.put("/api/v2/auth/users/USR_404/role", json={"role": "MEMBER"})
        assert resp.status_code == 404

    def test_unknown_role_is_422(self, admin_client):
        resp = admin_client.put("/api/v2/auth/users/USR_010/role", json={"role": "OWNER"})
        assert resp.status_code == 422

    def test_member_cannot_change_roles(self, client):
        resp = client.put("/api/v2/auth/users/USR_010/role", json={"role": "ADMIN"})
        assert resp.status_code == 403

    def test_reviewer_cannot_change_roles(self, reviewer_client):
        resp = reviewer_client.put("/api/v2/auth/users/USR_010/role", json={"role": "ADMIN"})
        assert resp.status_code == 403

    @pytest.mark.parametrize("role", ["REVIEWER", "ADMIN"])
    def test_self_registration_cannot_request_an_elevated_role(self, client, role):
        resp = client.post(
            "/api/v2/auth/register",
            json={
                "username": "newbie",
                "password": "longenough1",
                "group": "LIBRARY",
                "role": role,
            },
        )
        # Refused without an admin token (an admin caller may create these).
        assert resp.status_code == 403


class TestAdminUpdateUser:
    def test_admin_edits_another_user(self, admin_client):
        with patch("serving.routers.auth_router._auth") as auth:
            auth.admin_update_user.return_value = _make_user(uid="USR_010", group="LIBRARY")
            resp = admin_client.patch(
                "/api/v2/auth/users/USR_010",
                json={"full_name": "Nguyễn Văn A", "email": "a@x.vn", "group": "LIBRARY"},
            )
        assert resp.status_code == 200
        call = auth.admin_update_user.call_args
        assert call.args[1] == "USR_010"
        assert call.kwargs == {
            "full_name": "Nguyễn Văn A",
            "email": "a@x.vn",
            "group": "LIBRARY",
            "role": None,
            "requesting_user_id": call.kwargs["requesting_user_id"],
        }

    def test_role_in_the_edit_reaches_the_service(self, admin_client):
        """The edit form sends role with the group; dropping it silently was the bug."""
        with patch("serving.routers.auth_router._auth") as auth:
            auth.admin_update_user.return_value = _make_user(
                uid="USR_010", group="LIBRARY", role="REVIEWER"
            )
            resp = admin_client.patch(
                "/api/v2/auth/users/USR_010", json={"group": "LIBRARY", "role": "REVIEWER"}
            )
        assert resp.status_code == 200
        kwargs = auth.admin_update_user.call_args.kwargs
        assert (kwargs["group"], kwargs["role"]) == ("LIBRARY", "REVIEWER")
        assert kwargs["requesting_user_id"]

    def test_bad_role_is_422(self, admin_client):
        resp = admin_client.patch("/api/v2/auth/users/USR_010", json={"role": "BOSS"})
        assert resp.status_code == 422

    def test_refusal_is_400(self, admin_client):
        with patch("serving.routers.auth_router._auth") as auth:
            auth.admin_update_user.side_effect = ValueError("Email 'a@x.vn' is already in use")
            resp = admin_client.patch("/api/v2/auth/users/USR_010", json={"email": "a@x.vn"})
        assert resp.status_code == 400

    def test_unknown_user_is_404(self, admin_client):
        with patch("serving.routers.auth_router._auth") as auth:
            auth.admin_update_user.side_effect = ValueError("User not found")
            resp = admin_client.patch("/api/v2/auth/users/USR_404", json={"full_name": "x"})
        assert resp.status_code == 404

    def test_bad_group_is_422(self, admin_client):
        resp = admin_client.patch("/api/v2/auth/users/USR_010", json={"group": "STUDENT"})
        assert resp.status_code == 422

    def test_member_cannot_edit_others(self, client):
        resp = client.patch("/api/v2/auth/users/USR_010", json={"full_name": "x"})
        assert resp.status_code == 403

    def test_reviewer_cannot_edit_others(self, reviewer_client):
        resp = reviewer_client.patch("/api/v2/auth/users/USR_010", json={"full_name": "x"})
        assert resp.status_code == 403


class TestAdminCreateUser:
    def test_admin_creates_a_reviewer(self, admin_client):
        with patch("serving.routers.auth_router._auth") as auth:
            auth.admin_create_user.return_value = _make_user(
                uid="USR_011", group="LIBRARY", role="REVIEWER"
            )
            resp = admin_client.post(
                "/api/v2/auth/users",
                json={
                    "username": "hieudinh1",
                    "password": "matkhau123",
                    "full_name": "Hiệu đính 1",
                    "group": "LIBRARY",
                    "role": "REVIEWER",
                },
            )
        assert resp.status_code == 201
        kwargs = auth.admin_create_user.call_args.kwargs
        assert (kwargs["group"], kwargs["role"]) == ("LIBRARY", "REVIEWER")

    def test_refusal_is_400(self, admin_client):
        with patch("serving.routers.auth_router._auth") as auth:
            auth.admin_create_user.side_effect = ValueError(
                "Role REVIEWER requires the LIBRARY group"
            )
            resp = admin_client.post(
                "/api/v2/auth/users",
                json={"username": "abc", "password": "matkhau123", "role": "REVIEWER"},
            )
        assert resp.status_code == 400

    def test_short_password_is_422(self, admin_client):
        resp = admin_client.post(
            "/api/v2/auth/users", json={"username": "abc", "password": "short"}
        )
        assert resp.status_code == 422

    def test_member_cannot_create_users(self, client):
        resp = client.post("/api/v2/auth/users", json={"username": "abc", "password": "matkhau123"})
        assert resp.status_code == 403


class TestReviewerEvents:
    def test_reviewer_sees_library_document_events(self):
        from serving.routers.events_router import _event_visible_to

        cache = {"DOC_1": "LIBRARY", "DOC_2": "TEACHER"}
        assert _event_visible_to({"document_id": "DOC_1"}, "USR_003", "REVIEWER", cache)
        assert not _event_visible_to({"document_id": "DOC_2"}, "USR_003", "REVIEWER", cache)

    def test_reviewer_lookup_caches_the_owner_group(self):
        from serving.routers.events_router import _event_visible_to

        fake_doc = MagicMock()
        fake_doc.user_id = "USR_1"
        fake_doc.user.group = "LIBRARY"
        session = MagicMock()
        session.__enter__ = MagicMock(return_value=session)
        session.__exit__ = MagicMock(return_value=False)
        session.query.return_value.filter.return_value.first.return_value = fake_doc
        cache: dict = {}
        with patch("data.database.get_db_manager") as mock_dbm:
            mock_dbm.return_value.session.return_value = session
            assert _event_visible_to({"document_id": "DOC_5"}, "USR_003", "REVIEWER", cache)
        assert cache == {"DOC_5": "LIBRARY"}
