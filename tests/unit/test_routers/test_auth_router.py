from unittest.mock import MagicMock, patch

from api.dependencies import get_current_user, get_db
from services.auth_service import AuthService


def _user(role="MEMBER", status="ACTIVE"):
    u = MagicMock()
    u.id = "USR_001"
    u.username = "bob"
    u.full_name = "Bob"
    u.email = "bob@example.com"
    u.group = "TEACHER"
    u.role = role
    u.status = status
    u.created_at = None
    return u


class TestRegister:
    def test_success_returns_201(self, client):
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.register_user.return_value = _user()
            resp = client.post(
                "/api/v2/auth/register",
                json={
                    "username": "bob",
                    "password": "pass12345",
                    "group": "TEACHER",
                    "role": "MEMBER",
                },
            )
        assert resp.status_code == 201
        assert resp.json()["username"] == "bob"

    def test_duplicate_username_returns_400(self, client):
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.register_user.side_effect = ValueError("Username taken")
            resp = client.post(
                "/api/v2/auth/register",
                json={
                    "username": "bob",
                    "password": "pass12345",
                    "group": "TEACHER",
                    "role": "MEMBER",
                },
            )
        assert resp.status_code == 400


class TestRegisterByAdmin:
    """The user manager creates accounts through /register: an admin caller gets
    an ACTIVE account with the requested role; anyone else stays MEMBER + pending."""

    BODY = {"username": "rev1", "password": "pass12345", "group": "LIBRARY"}

    def _as(self, user):
        from api.dependencies import get_optional_admin
        from serving.workflow_api import app

        app.dependency_overrides[get_optional_admin] = lambda: user

    def test_admin_creates_an_active_reviewer(self, client, admin_user):
        self._as(admin_user)
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.admin_create_user.return_value = _user(role="REVIEWER")
            resp = client.post("/api/v2/auth/register", json={**self.BODY, "role": "REVIEWER"})
        assert resp.status_code == 201
        kwargs = mock_auth.admin_create_user.call_args.kwargs
        assert (kwargs["group"], kwargs["role"]) == ("LIBRARY", "REVIEWER")
        mock_auth.register_user.assert_not_called()

    def test_admin_created_member_skips_approval_too(self, client, admin_user):
        self._as(admin_user)
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.admin_create_user.return_value = _user()
            resp = client.post("/api/v2/auth/register", json={**self.BODY, "role": "MEMBER"})
        assert resp.status_code == 201
        mock_auth.admin_create_user.assert_called_once()
        mock_auth.register_user.assert_not_called()

    def test_admin_refusal_is_400(self, client, admin_user):
        self._as(admin_user)
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.admin_create_user.side_effect = ValueError(
                "Role REVIEWER requires the LIBRARY group"
            )
            resp = client.post(
                "/api/v2/auth/register",
                json={**self.BODY, "group": "TEACHER", "role": "REVIEWER"},
            )
        assert resp.status_code == 400

    def test_anonymous_cannot_ask_for_reviewer(self, client):
        self._as(None)
        with patch("serving.routers.auth_router._auth") as mock_auth:
            resp = client.post("/api/v2/auth/register", json={**self.BODY, "role": "REVIEWER"})
        assert resp.status_code == 403
        mock_auth.register_user.assert_not_called()
        mock_auth.admin_create_user.assert_not_called()

    def test_anonymous_member_still_self_registers(self, client):
        self._as(None)
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.register_user.return_value = _user(status="PENDING_APPROVAL")
            resp = client.post("/api/v2/auth/register", json=self.BODY)
        assert resp.status_code == 201
        mock_auth.register_user.assert_called_once()
        mock_auth.admin_create_user.assert_not_called()


class TestOptionalAdmin:
    def _call(self, token, user):
        from api.dependencies import get_optional_admin

        db = MagicMock()
        db.query.return_value.filter.return_value.first.return_value = user
        with patch("services.auth_service.AuthService.decode_token", return_value={"sub": "U"}):
            return get_optional_admin(token=token, db=db)

    def test_no_token_is_anonymous(self):
        assert self._call(None, _user(role="ADMIN")) is None

    def test_member_token_is_anonymous(self):
        assert self._call("t", _user(role="MEMBER")) is None

    def test_inactive_admin_is_anonymous(self):
        assert self._call("t", _user(role="ADMIN", status="DISABLED")) is None

    def test_active_admin_is_returned(self):
        admin = _user(role="ADMIN")
        assert self._call("t", admin) is admin


class TestLogin:
    def test_success_returns_token(self, client):
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.authenticate.return_value = _user()
            mock_auth.create_access_token.return_value = "jwt.tok.en"
            resp = client.post("/api/v2/auth/login", json={"username": "bob", "password": "pass"})
        assert resp.status_code == 200
        assert resp.json()["access_token"] == "jwt.tok.en"

    def test_invalid_credentials_returns_401(self, client):
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.authenticate.return_value = None
            resp = client.post("/api/v2/auth/login", json={"username": "bob", "password": "wrong"})
        assert resp.status_code == 401

    def test_inactive_account_returns_403(self, client):
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.authenticate.return_value = _user(status="PENDING_APPROVAL")
            resp = client.post("/api/v2/auth/login", json={"username": "bob", "password": "pass"})
        assert resp.status_code == 403


class TestMe:
    def test_returns_current_user(self, client, member_user):
        resp = client.get("/api/v2/auth/me")
        assert resp.status_code == 200
        assert resp.json()["id"] == member_user.id


class TestApproveUser:
    def test_success(self, admin_client):
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.approve_user.return_value = _user()
            resp = admin_client.post("/api/v2/auth/approve/USR_001")
        assert resp.status_code == 200

    def test_user_not_found_returns_404(self, admin_client):
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.approve_user.side_effect = ValueError("Not found")
            resp = admin_client.post("/api/v2/auth/approve/USR_999")
        assert resp.status_code == 404

    def test_member_cannot_approve_returns_403(self, client):
        resp = client.post("/api/v2/auth/approve/USR_001")
        assert resp.status_code == 403


class TestListUsers:
    def test_success(self, admin_client):
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.list_users.return_value = [_user()]
            resp = admin_client.get("/api/v2/auth/users")
        assert resp.status_code == 200
        assert len(resp.json()) == 1
        mock_auth.list_users.assert_called_once()
        assert mock_auth.list_users.call_args.kwargs["username"] is None

    def test_search_by_username(self, admin_client):
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.list_users.return_value = [_user()]
            resp = admin_client.get("/api/v2/auth/users?q=bob")
        assert resp.status_code == 200
        mock_auth.list_users.assert_called_once()
        assert mock_auth.list_users.call_args.kwargs["username"] == "bob"

    def test_member_cannot_list_returns_403(self, client):
        resp = client.get("/api/v2/auth/users")
        assert resp.status_code == 403


class TestDeleteUser:
    def test_success_returns_204(self, admin_client):
        with patch("serving.routers.auth_router._auth") as mock_auth:
            resp = admin_client.delete("/api/v2/auth/users/USR_002")
        assert resp.status_code == 204
        mock_auth.delete_user.assert_called_once()

    def test_not_found_returns_404(self, admin_client):
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.delete_user.side_effect = ValueError("User not found")
            resp = admin_client.delete("/api/v2/auth/users/USR_999")
        assert resp.status_code == 404

    def test_cannot_delete_self_returns_400(self, admin_client):
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.delete_user.side_effect = ValueError("Cannot delete your own account")
            resp = admin_client.delete("/api/v2/auth/users/USR_ADMIN")
        assert resp.status_code == 400

    def test_member_cannot_delete_returns_403(self, client):
        resp = client.delete("/api/v2/auth/users/USR_002")
        assert resp.status_code == 403


class TestUpdateProfile:
    def test_success_returns_updated_user(self, client):
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.update_profile.return_value = _user()
            resp = client.patch("/api/v2/auth/me", json={"full_name": "New Name"})
        assert resp.status_code == 200
        assert resp.json()["username"] == "bob"

    def test_email_conflict_returns_400(self, client):
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.update_profile.side_effect = ValueError("Email already in use")
            resp = client.patch("/api/v2/auth/me", json={"email": "taken@example.com"})
        assert resp.status_code == 400

    def test_unauthenticated_returns_401(self):
        from fastapi.testclient import TestClient

        from serving.workflow_api import app

        bare = TestClient(app, raise_server_exceptions=False)
        resp = bare.patch("/api/v2/auth/me", json={"full_name": "X"})
        assert resp.status_code in (401, 403)


class TestChangePassword:
    def test_success_returns_204(self, client):
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.change_password.return_value = _user()
            resp = client.put(
                "/api/v2/auth/me/password",
                json={
                    "current_password": "secret123",
                    "new_password": "newpass456",
                },
            )
        assert resp.status_code == 204

    def test_wrong_current_password_returns_400(self, client):
        with patch("serving.routers.auth_router._auth") as mock_auth:
            mock_auth.change_password.side_effect = ValueError("Incorrect password")
            resp = client.put(
                "/api/v2/auth/me/password",
                json={
                    "current_password": "wrong",
                    "new_password": "newpass456",
                },
            )
        assert resp.status_code == 400

    def test_short_new_password_returns_422(self, client):
        resp = client.put(
            "/api/v2/auth/me/password",
            json={
                "current_password": "secret123",
                "new_password": "ab",
            },
        )
        assert resp.status_code == 422


class TestRefreshToken:
    """POST /auth/refresh: a new token carrying the role and group stored in the DB.

    The FE reads the role claim for its menus; after an admin changes the role,
    the old token is stale until refreshed (or until the next login).
    """

    def test_returns_token_with_current_db_role_and_group(self, mock_db):
        from fastapi.testclient import TestClient

        from serving.workflow_api import app

        reviewer = _user(role="REVIEWER")
        reviewer.group = "LIBRARY"
        app.dependency_overrides[get_current_user] = lambda: reviewer
        app.dependency_overrides[get_db] = lambda: mock_db
        try:
            resp = TestClient(app).post("/api/v2/auth/refresh")
        finally:
            app.dependency_overrides.clear()
        assert resp.status_code == 200
        body = resp.json()
        assert body["token_type"] == "bearer"
        claims = AuthService.decode_token(body["access_token"])
        assert (claims["sub"], claims["role"], claims["group"]) == (
            "USR_001",
            "REVIEWER",
            "LIBRARY",
        )

    def test_refreshed_token_keeps_the_original_expiry(self, mock_db):
        """Refresh updates the claims only; it must not extend a session forever."""
        from datetime import timedelta

        old = AuthService.create_access_token(
            {"sub": "USR_001", "role": "MEMBER", "group": "TEACHER"},
            expires_delta=timedelta(minutes=10),
        )
        reviewer = _user(role="REVIEWER")
        reviewer.group = "LIBRARY"
        resp = _real_auth_call(mock_db, reviewer, "post", "/api/v2/auth/refresh", old)
        assert resp.status_code == 200
        new_claims = AuthService.decode_token(resp.json()["access_token"])
        assert new_claims["role"] == "REVIEWER"
        assert abs(new_claims["exp"] - AuthService.decode_token(old)["exp"]) <= 1

    def test_without_token_is_401(self):
        from fastapi.testclient import TestClient

        from serving.workflow_api import app

        resp = TestClient(app).post("/api/v2/auth/refresh")
        assert resp.status_code == 401

    def test_inactive_user_cannot_refresh(self, mock_db):
        token = _token(role="MEMBER", group="TEACHER")
        resp = _real_auth_call(
            mock_db, _user(status="DISABLED"), "post", "/api/v2/auth/refresh", token
        )
        assert resp.status_code == 403

    def test_does_not_touch_the_login_limiter(self, mock_db):
        token = _token(role="MEMBER", group="TEACHER")
        with patch("serving.routers.auth_router.login_limiter") as limiter:
            resp = _real_auth_call(mock_db, _user(), "post", "/api/v2/auth/refresh", token)
        assert resp.status_code == 200
        assert limiter.method_calls == []


class TestStaleTokenHeader:
    """X-Auth-Stale: 1 when the token's role/group claim no longer matches the DB."""

    def test_role_changed_marks_response_stale(self, mock_db):
        token = _token(role="MEMBER", group="TEACHER")
        resp = _real_auth_call(mock_db, _user(role="ADMIN"), "get", "/api/v2/auth/me", token)
        assert resp.status_code == 200
        assert resp.headers.get("X-Auth-Stale") == "1"

    def test_group_changed_marks_response_stale(self, mock_db):
        token = _token(role="MEMBER", group="LIBRARY")
        resp = _real_auth_call(mock_db, _user(), "get", "/api/v2/auth/me", token)
        assert resp.headers.get("X-Auth-Stale") == "1"

    def test_matching_claims_have_no_header(self, mock_db):
        token = _token(role="MEMBER", group="TEACHER")
        resp = _real_auth_call(mock_db, _user(), "get", "/api/v2/auth/me", token)
        assert resp.status_code == 200
        assert "X-Auth-Stale" not in resp.headers

    def test_stale_header_also_on_a_refused_request(self, mock_db):
        # A demoted user calling an admin route still learns to refresh.
        token = _token(role="ADMIN", group="TEACHER")
        resp = _real_auth_call(mock_db, _user(), "get", "/api/v2/auth/users", token)
        assert resp.status_code == 403
        assert resp.headers.get("X-Auth-Stale") == "1"

    def test_refreshed_token_is_no_longer_stale(self, mock_db):
        old = _token(role="MEMBER", group="TEACHER")
        reviewer = _user(role="REVIEWER")
        reviewer.group = "LIBRARY"
        fresh = _real_auth_call(mock_db, reviewer, "post", "/api/v2/auth/refresh", old)
        assert fresh.headers.get("X-Auth-Stale") == "1"
        new = fresh.json()["access_token"]
        resp = _real_auth_call(mock_db, reviewer, "get", "/api/v2/auth/me", new)
        assert "X-Auth-Stale" not in resp.headers

    def test_anonymous_request_has_no_header(self):
        from fastapi.testclient import TestClient

        from serving.workflow_api import app

        resp = TestClient(app).get("/health/live")
        assert "X-Auth-Stale" not in resp.headers


def _token(role: str, group: str) -> str:
    return AuthService.create_access_token({"sub": "USR_001", "role": role, "group": group})


def _real_auth_call(mock_db, db_user, method: str, path: str, token: str):
    """Run the real get_current_user against a DB that returns ``db_user``."""
    from fastapi.testclient import TestClient

    from serving.workflow_api import app

    mock_db.query.return_value.filter.return_value.first.return_value = db_user
    app.dependency_overrides[get_db] = lambda: mock_db
    try:
        client = TestClient(app, raise_server_exceptions=True)
        return getattr(client, method)(path, headers={"Authorization": f"Bearer {token}"})
    finally:
        app.dependency_overrides.clear()
