"""ADMIN grants and revokes roles: MEMBER, REVIEWER ("Hiệu đính, phê duyệt"), ADMIN."""

import pytest

from data.db_models import User
from services.auth_service import AuthService


@pytest.fixture
def db(test_db_session):
    for uid, group, role in [
        ("USR_SR_ADM", "LIBRARY", "ADMIN"),
        ("USR_SR_LIB", "LIBRARY", "MEMBER"),
        ("USR_SR_TEA", "TEACHER", "MEMBER"),
    ]:
        user = test_db_session.get(User, uid)
        if user is None:
            test_db_session.add(
                User(id=uid, username=uid.lower(), password_hash="x", group=group, role=role)
            )
        else:
            user.role = role
    test_db_session.commit()
    return test_db_session


def test_library_member_becomes_reviewer_and_back(db):
    auth = AuthService()
    assert auth.set_role(db, "USR_SR_LIB", "REVIEWER", requesting_user_id="USR_SR_ADM").role == (
        "REVIEWER"
    )
    assert auth.set_role(db, "USR_SR_LIB", "MEMBER", requesting_user_id="USR_SR_ADM").role == (
        "MEMBER"
    )


def test_teacher_cannot_be_reviewer(db):
    with pytest.raises(ValueError, match="LIBRARY"):
        AuthService().set_role(db, "USR_SR_TEA", "REVIEWER", requesting_user_id="USR_SR_ADM")
    assert db.get(User, "USR_SR_TEA").role == "MEMBER"


def test_teacher_can_be_made_admin(db):
    user = AuthService().set_role(db, "USR_SR_TEA", "ADMIN", requesting_user_id="USR_SR_ADM")
    assert user.role == "ADMIN"


def test_unknown_role_is_refused(db):
    with pytest.raises(ValueError):
        AuthService().set_role(db, "USR_SR_LIB", "OWNER", requesting_user_id="USR_SR_ADM")


def test_admin_cannot_change_own_role(db):
    with pytest.raises(ValueError, match="own"):
        AuthService().set_role(db, "USR_SR_ADM", "MEMBER", requesting_user_id="USR_SR_ADM")


def test_unknown_user(db):
    with pytest.raises(ValueError, match="not found"):
        AuthService().set_role(db, "USR_NOPE", "MEMBER", requesting_user_id="USR_SR_ADM")


def test_self_registration_still_refuses_reviewer(db):
    with pytest.raises(ValueError):
        AuthService().register_user(db, username="sr_new", password="longenough1", role="REVIEWER")
