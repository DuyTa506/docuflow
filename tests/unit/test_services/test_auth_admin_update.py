"""ADMIN edits another user's profile: full name, email, group."""

import pytest

from data.db_models import User
from services.auth_service import AuthService


@pytest.fixture
def db(test_db_session):
    for uid, group, role, email in [
        ("USR_AU_LIB", "LIBRARY", "MEMBER", "lib@x.vn"),
        ("USR_AU_REV", "LIBRARY", "REVIEWER", "rev@x.vn"),
        ("USR_AU_TEA", "TEACHER", "MEMBER", "tea@x.vn"),
    ]:
        user = test_db_session.get(User, uid)
        if user is None:
            user = User(id=uid, username=uid.lower(), password_hash="x")
            test_db_session.add(user)
        user.group, user.role, user.email, user.full_name = group, role, email, "Cu"
    test_db_session.commit()
    return test_db_session


def test_updates_name_email_and_group(db):
    user = AuthService().admin_update_user(
        db, "USR_AU_TEA", full_name="Nguyễn Văn A", email="a@x.vn", group="LIBRARY"
    )
    assert (user.full_name, user.email, user.group) == ("Nguyễn Văn A", "a@x.vn", "LIBRARY")


def test_omitted_fields_stay(db):
    user = AuthService().admin_update_user(db, "USR_AU_LIB", full_name="Mới")
    assert (user.full_name, user.email, user.group) == ("Mới", "lib@x.vn", "LIBRARY")


def test_email_taken_by_someone_else_is_refused(db):
    with pytest.raises(ValueError, match="already in use"):
        AuthService().admin_update_user(db, "USR_AU_LIB", email="tea@x.vn")


def test_reviewer_cannot_leave_library(db):
    with pytest.raises(ValueError, match="REVIEWER"):
        AuthService().admin_update_user(db, "USR_AU_REV", group="TEACHER")
    assert db.get(User, "USR_AU_REV").group == "LIBRARY"


def test_unknown_group_is_refused(db):
    with pytest.raises(ValueError, match="group"):
        AuthService().admin_update_user(db, "USR_AU_LIB", group="STUDENT")


def test_unknown_user(db):
    with pytest.raises(ValueError, match="not found"):
        AuthService().admin_update_user(db, "USR_NOPE", full_name="x")
