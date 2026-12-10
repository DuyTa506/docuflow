"""Startup schema init: never log the DB password; serialize DDL across processes.

`create_tables` printed the full DATABASE_URL (password included) on every API and
worker start — 55 times in a week of journal. And every process ran the same
CREATE OR REPLACE FUNCTION / DROP+CREATE TRIGGER at once, so a worker crashed now
and then with `tuple concurrently updated` (5 times in a week).
"""

import logging
from contextlib import contextmanager
from unittest.mock import patch

from data.database import DatabaseManager, masked_database_url

URL = "postgresql+psycopg2://docuflow:s3cr3t-pw@localhost:5433/docuflow"


def test_masked_url_hides_the_password():
    masked = masked_database_url(URL)
    assert "s3cr3t-pw" not in masked
    assert masked.startswith("postgresql+psycopg2://docuflow:")
    assert masked.endswith("@localhost:5433/docuflow")


def test_masked_url_of_sqlite_is_unchanged():
    assert masked_database_url("sqlite:///./x.db") == "sqlite:///./x.db"


def test_masked_url_never_echoes_garbage():
    assert "pw" not in masked_database_url("not a url pw")


def _manager(events):
    """A Postgres DatabaseManager whose engine only records what runs inside it."""

    class Conn:
        def execute(self, stmt, *args, **kwargs):
            events.append(("sql", str(stmt)))

    class Engine:
        @contextmanager
        def begin(self):
            events.append("begin")
            yield Conn()
            events.append("commit")

    manager = DatabaseManager.__new__(DatabaseManager)
    manager.database_url = URL
    manager.is_sqlite, manager.is_postgres = False, True
    manager.engine = Engine()
    return manager


def test_create_tables_logs_a_masked_url_and_prints_nothing(caplog, capsys):
    manager = _manager([])
    with (
        patch("data.database.Base.metadata.create_all"),
        patch.object(DatabaseManager, "_migrate_schema"),
        caplog.at_level(logging.INFO, logger="data.database"),
    ):
        manager.create_tables()

    assert "s3cr3t-pw" not in caplog.text
    assert "localhost:5433/docuflow" in caplog.text
    assert "s3cr3t-pw" not in capsys.readouterr().out


def test_schema_init_runs_under_one_advisory_xact_lock():
    events = []
    manager = _manager(events)
    with (
        patch(
            "data.database.Base.metadata.create_all",
            side_effect=lambda **kw: events.append("create_all"),
        ),
        patch.object(
            DatabaseManager, "_migrate_schema", side_effect=lambda: events.append("migrate")
        ),
    ):
        manager.create_tables()

    assert events[0] == "begin"
    kind, sql = events[1]
    assert "pg_advisory_xact_lock" in sql
    # All DDL happens while the lock's transaction is still open.
    assert events[2:] == ["create_all", "migrate", "commit"]


def test_sqlite_takes_no_advisory_lock():
    events = []
    manager = _manager(events)
    manager.is_sqlite, manager.is_postgres = True, False
    with (
        patch("data.database.Base.metadata.create_all"),
        patch.object(DatabaseManager, "_migrate_schema"),
    ):
        manager.create_tables()

    assert not any("advisory" in str(e) for e in events)
