"""scripts/init_db.py creates the default admin without passlib."""

import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from data.db_models import Base, User
from data.id_generator import IdGenerator
from services.auth_service import AuthService

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts" / "init_db.py"


class _SqliteManager:
    def __init__(self):
        engine = create_engine("sqlite:///:memory:")
        Base.metadata.create_all(engine)
        self._Session = sessionmaker(bind=engine)
        with self.session() as session:
            IdGenerator.seed_sequences(session)

    @contextmanager
    def session(self):
        session = self._Session()
        try:
            yield session
            session.commit()
        finally:
            session.close()


def test_default_admin_created_with_verifiable_hash(monkeypatch):
    monkeypatch.setitem(sys.modules, "passlib", None)
    monkeypatch.setitem(sys.modules, "passlib.context", None)
    monkeypatch.delenv("DOCUFLOW_PROD", raising=False)
    spec = importlib.util.spec_from_file_location("_init_db_script", _SCRIPT)
    init_db = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(init_db)
    monkeypatch.setattr(init_db.settings, "admin_password", "Admin-Pass-2026")

    manager = _SqliteManager()
    init_db._create_default_admin(manager)

    with manager.session() as session:
        admin = session.query(User).filter(User.role == "ADMIN").one()
        assert admin.password_hash.startswith("$2b$12$")
        assert AuthService.verify_password("Admin-Pass-2026", admin.password_hash)
