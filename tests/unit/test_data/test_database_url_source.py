"""Scripts and tests must reach the database the .env names, as the service does.

`data/database.py` read `os.getenv("DATABASE_URL")` at import. systemd exports the
.env, so the API worked; `pytest`, `scripts/init_db.py` and every migration run by
hand did not, fell back to `docuflow:docuflow@…`, and — after the password was
hardened — failed authentication (17 unit tests, 2026-12-03).
"""

import importlib

from config.settings import settings


def test_default_url_comes_from_settings(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setattr(settings, "database_url", "postgresql+psycopg2://u:secret@h:5433/db")
    import data.database as database

    try:
        importlib.reload(database)
        assert database.DATABASE_URL == "postgresql+psycopg2://u:secret@h:5433/db"
    finally:
        monkeypatch.undo()
        importlib.reload(database)
