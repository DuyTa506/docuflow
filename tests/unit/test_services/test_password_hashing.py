"""Password hashing without passlib: existing hashes keep verifying.

The two fixtures were produced by passlib 1.7.4 ``CryptContext(schemes=["bcrypt"])``
(bcrypt 4.3.0) before passlib was removed, so they pin the stored format.
"""

import importlib.util
import sys
from pathlib import Path

import bcrypt
import pytest

from services.auth_service import AuthService

PASSLIB_PASSWORD = "Passlib-Fixture-ñ-2026"
PASSLIB_HASH = "$2b$12$ftcjE8.dzhc8n0IZQdyyEucfrNQzIkIF4WJWUuop9YljoUaXZjUYy"

# 93 UTF-8 bytes; passlib hashed only the first 72 bytes.
PASSLIB_LONG_PASSWORD = "mật-khẩu-" + "é" * 40
PASSLIB_LONG_HASH = "$2b$12$Xgk.ME77Snp4IFBvjBEW7OQD4v3DNEhb8hvEC8yzbbMR456H4eaGS"


def test_auth_service_imports_without_passlib(monkeypatch):
    monkeypatch.setitem(sys.modules, "passlib", None)
    monkeypatch.setitem(sys.modules, "passlib.context", None)
    path = Path(__file__).resolve().parents[3] / "services" / "auth_service.py"
    spec = importlib.util.spec_from_file_location("_auth_service_no_passlib", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.AuthService.verify_password(PASSLIB_PASSWORD, PASSLIB_HASH)


def test_passlib_hash_verifies():
    assert AuthService.verify_password(PASSLIB_PASSWORD, PASSLIB_HASH)


def test_wrong_password_fails_on_passlib_hash():
    assert not AuthService.verify_password("Passlib-Fixture-n-2026", PASSLIB_HASH)


def test_new_hash_keeps_format_and_cost():
    hashed = AuthService.hash_password("secret123")
    assert hashed.startswith("$2b$12$") and len(hashed) == 60
    assert AuthService.verify_password("secret123", hashed)
    assert not AuthService.verify_password("secret124", hashed)
    assert bcrypt.checkpw(b"secret123", hashed.encode())


def test_long_non_ascii_passlib_hash_truncates_at_72_bytes():
    assert AuthService.verify_password(PASSLIB_LONG_PASSWORD, PASSLIB_LONG_HASH)
    # Same first 72 bytes (30 x "é" reaches past byte 72) -> same hash input.
    assert AuthService.verify_password("mật-khẩu-" + "é" * 30, PASSLIB_LONG_HASH)
    # 71 bytes is a different secret.
    assert not AuthService.verify_password("mật-khẩu-" + "é" * 29, PASSLIB_LONG_HASH)


def test_new_hash_of_long_password_matches_passlib_truncation():
    hashed = AuthService.hash_password(PASSLIB_LONG_PASSWORD)
    assert AuthService.verify_password("mật-khẩu-" + "é" * 30, hashed)
    assert not AuthService.verify_password("mật-khẩu-" + "é" * 29, hashed)


def test_null_byte_rejected_like_passlib():
    with pytest.raises(ValueError):
        AuthService.hash_password("a\x00b")
    with pytest.raises(ValueError):
        AuthService.verify_password("a\x00b", PASSLIB_HASH)


def test_unidentifiable_hash_raises_value_error_and_none_is_false():
    with pytest.raises(ValueError):
        AuthService.verify_password("x", "hashed:x")
    assert AuthService.verify_password("x", None) is False
