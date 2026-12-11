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


# ── Role in the same edit: group and role are checked together ───────────


def test_teacher_member_becomes_library_reviewer_in_one_edit(db):
    user = AuthService().admin_update_user(db, "USR_AU_TEA", group="LIBRARY", role="REVIEWER")
    assert (user.group, user.role) == ("LIBRARY", "REVIEWER")


def test_reviewer_moves_to_teacher_when_demoted_in_the_same_edit(db):
    user = AuthService().admin_update_user(db, "USR_AU_REV", group="TEACHER", role="MEMBER")
    assert (user.group, user.role) == ("TEACHER", "MEMBER")


def test_teacher_cannot_be_made_reviewer(db):
    with pytest.raises(ValueError, match="REVIEWER"):
        AuthService().admin_update_user(db, "USR_AU_TEA", role="REVIEWER")
    assert db.get(User, "USR_AU_TEA").role == "MEMBER"


def test_unknown_role_is_refused(db):
    with pytest.raises(ValueError, match="role"):
        AuthService().admin_update_user(db, "USR_AU_LIB", role="BOSS")


def test_admin_cannot_change_own_role(db):
    with pytest.raises(ValueError, match="own role"):
        AuthService().admin_update_user(
            db, "USR_AU_LIB", role="ADMIN", requesting_user_id="USR_AU_LIB"
        )


def test_same_role_on_self_is_not_a_change(db):
    user = AuthService().admin_update_user(
        db, "USR_AU_LIB", full_name="Tôi", role="MEMBER", requesting_user_id="USR_AU_LIB"
    )
    assert user.full_name == "Tôi"


# ── Admin creates an account directly ───────────────────────────────────


def test_admin_creates_an_active_library_reviewer(db):
    from data.id_generator import IdGenerator

    IdGenerator.seed_sequences(db)
    user = AuthService().admin_create_user(
        db, username="new_rev", password="matkhau123", group="LIBRARY", role="REVIEWER"
    )
    assert (user.group, user.role, user.status) == ("LIBRARY", "REVIEWER", "ACTIVE")
    assert user.password_hash != "matkhau123"


def test_admin_cannot_create_a_teacher_reviewer(db):
    with pytest.raises(ValueError, match="REVIEWER"):
        AuthService().admin_create_user(
            db, username="bad_rev", password="matkhau123", group="TEACHER", role="REVIEWER"
        )
    assert db.query(User).filter(User.username == "bad_rev").first() is None


def test_admin_create_refuses_a_taken_username_or_email(db):
    with pytest.raises(ValueError, match="already"):
        AuthService().admin_create_user(db, username="usr_au_lib", password="matkhau123")
    with pytest.raises(ValueError, match="already"):
        AuthService().admin_create_user(
            db, username="fresh", password="matkhau123", email="tea@x.vn"
        )
