"""
Database connection and session management.

Provides utilities for creating database engine, sessions, and table initialization.

Session factory for FastAPI dependency injection:
    Use ``api.dependencies.get_db`` — the canonical FastAPI dependency.
    Do NOT use the removed ``data.database.get_db`` (deleted — was duplicate).
"""

import logging
import os
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

from config.settings import settings

from .db_models import Base
from .search_vectors import (
    HAN_CHARS,
    OFFLOADED_VECTOR_COLUMNS,
    SEARCH_VECTOR_COLUMNS,
    add_column_ddl,
    add_plain_column_ddl,
    drop_column_ddl,
    tsvector_sql,
)

# Default database path (can be overridden via environment variable)
DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "document_store.db",
)

# From settings, not os.getenv: only systemd exports the .env into the
# environment, so scripts and tests run by hand used to fall back to the
# default credentials.
DATABASE_URL = settings.database_url

logger = logging.getLogger(__name__)

# Every process (API, each worker) runs the startup DDL; this key makes them take
# turns. Concurrent CREATE OR REPLACE FUNCTION crashed workers with
# "tuple concurrently updated".
_SCHEMA_INIT_LOCK_KEY = 0xD0CF_5C01


def masked_database_url(url: str) -> str:
    """The URL with its password replaced, safe for logs."""
    try:
        return make_url(url).render_as_string(hide_password=True)
    except Exception:
        return "<unparseable database url>"


# Additive column migrations applied idempotently on startup.
# FROZEN: do not add new keys here. New schema changes go through Alembic
# (`alembic revision --autogenerate` then `alembic upgrade head`). This dict
# remains so existing hosts that have not been stamped still pick up the
# historical columns on boot. See alembic/README.md.
_ADDITIVE_COLUMNS: dict[str, dict[str, str]] = {
    "translations": {
        "translated_file_path": "VARCHAR",
        "translated_elements": "TEXT",
        "translation_mode": "VARCHAR",
        "translated_content_key": "VARCHAR",
        "translated_elements_key": "VARCHAR",
    },
    "digitized_texts": {
        "text_overridden": "BOOLEAN DEFAULT 0",
        "ocr_content_key": "VARCHAR",
        "normalized_content_key": "VARCHAR",
    },
    "pages": {
        "page_type": "VARCHAR",
        "image_key": "VARCHAR",
    },
    "layout_elements": {
        "crop_image_key": "VARCHAR",
    },
    "tree_indices": {
        "tree_data_key": "VARCHAR",
    },
    "tasks": {
        "started_at": "TIMESTAMP",
        "completed_at": "TIMESTAMP",
        "progress_meta": "JSON",
        "eta": "JSON",
        "eta_estimator_state": "JSON",
    },
}


# Word search reads these server-generated columns (services/search_service.py),
# so no query plan ever re-parses the full text. The ORM leaves them unmapped and
# never writes them. The old expression index is superseded by the column index.
_SEARCH_VECTOR_DDL: tuple[str, ...] = (
    *(
        ddl
        for table, source, column, index in SEARCH_VECTOR_COLUMNS
        for ddl in add_column_ddl(table, column, index, tsvector_sql(source))
    ),
    "DROP INDEX IF EXISTS ix_digitized_texts_fts",
)

# Same words for text offloaded to MinIO: plain columns the app writes
# (data/search_vectors.sync_offloaded_vector). Same DDL as Alembic 009.
_OFFLOADED_VECTOR_DDL: tuple[str, ...] = tuple(
    ddl
    for table, _inline, _key, column, index in OFFLOADED_VECTOR_COLUMNS
    for ddl in add_plain_column_ddl(table, column, index)
)

_GENERATION_EXPRESSION_SQL = (
    "SELECT generation_expression FROM information_schema.columns "
    "WHERE table_schema = current_schema() AND table_name = :table AND column_name = :column"
)


class DatabaseManager:
    """Manages database connections and sessions."""

    def __init__(self, database_url: str = None):
        self.database_url = database_url or DATABASE_URL
        self.is_sqlite = self.database_url.startswith("sqlite")
        self.is_postgres = "postgresql" in self.database_url

        if self.is_sqlite:
            self.engine = create_engine(
                self.database_url,
                connect_args={"check_same_thread": False},
                echo=False,
            )
            with self.engine.connect() as conn:
                conn.execute(text("PRAGMA journal_mode=WAL"))
                conn.commit()
        else:
            self.engine = create_engine(
                self.database_url,
                pool_size=10,
                max_overflow=20,
                pool_pre_ping=True,
                echo=False,
            )

        self.SessionLocal = sessionmaker(
            autocommit=False,
            autoflush=False,
            bind=self.engine,
        )

    def create_tables(self):
        """Create all database tables."""
        with self._schema_init_lock():
            Base.metadata.create_all(bind=self.engine)
            self._migrate_schema()
        logger.info("Database tables created at: %s", masked_database_url(self.database_url))

    @contextmanager
    def _schema_init_lock(self):
        """Hold a Postgres advisory lock for the whole schema init, one process at a time.

        A transaction-scoped lock on its own connection: released at commit, or when the
        connection dies, so a crashed process can never leave it held."""
        if not self.is_postgres:
            yield
            return
        with self.engine.begin() as conn:
            conn.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": _SCHEMA_INIT_LOCK_KEY})
            yield

    def _migrate_schema(self):
        """Add columns to existing DBs without dropping data (SQLite + Postgres)."""
        insp = inspect(self.engine)
        table_names = set(insp.get_table_names())
        if not table_names:
            return

        with self.engine.begin() as conn:
            for table, additions in _ADDITIVE_COLUMNS.items():
                if table not in table_names:
                    continue
                existing = {c["name"] for c in insp.get_columns(table)}
                for col, col_type in additions.items():
                    if col not in existing:
                        if self.is_postgres and "BOOLEAN DEFAULT" in col_type:
                            ddl_type = "BOOLEAN DEFAULT FALSE"
                        else:
                            ddl_type = col_type
                        conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {col} {ddl_type}"))

        self._ensure_indexes()
        if self.is_postgres:
            self._ensure_postgres_fts()
            self._ensure_postgres_task_notify()

    def _ensure_indexes(self):
        """Create composite indexes idempotently."""
        indexes = {
            "ix_documents_user_created": (
                "CREATE INDEX IF NOT EXISTS ix_documents_user_created "
                "ON documents (user_id, created_at)"
            ),
            "ix_pages_document_page_number": (
                "CREATE INDEX IF NOT EXISTS ix_pages_document_page_number "
                "ON pages (document_id, page_number)"
            ),
            "ix_layout_elements_page_sequence": (
                "CREATE INDEX IF NOT EXISTS ix_layout_elements_page_sequence "
                "ON layout_elements (page_id, sequence_order)"
            ),
            "ix_layout_elements_page_label": (
                "CREATE INDEX IF NOT EXISTS ix_layout_elements_page_label "
                "ON layout_elements (page_id, label)"
            ),
            "ix_tasks_document_type_status_created": (
                "CREATE INDEX IF NOT EXISTS ix_tasks_document_type_status_created "
                "ON tasks (document_id, task_type, status, created_at)"
            ),
            "ix_task_eta_observations_profile_created": (
                "CREATE INDEX IF NOT EXISTS ix_task_eta_observations_profile_created "
                "ON task_eta_observations (pipeline, mode_stage, feature_bucket, created_at)"
            ),
            "ix_task_eta_profiles_lookup": (
                "CREATE INDEX IF NOT EXISTS ix_task_eta_profiles_lookup "
                "ON task_eta_profiles (pipeline, mode_stage, feature_bucket)"
            ),
        }
        insp = inspect(self.engine)
        existing = set()
        for table in insp.get_table_names():
            for idx in insp.get_indexes(table):
                existing.add(idx.get("name"))

        with self.engine.begin() as conn:
            for name, ddl in indexes.items():
                if name not in existing:
                    conn.execute(text(ddl))

    def _ensure_postgres_fts(self):
        """Stored tsvector columns + GIN for word search (same DDL as Alembic 008/009).

        A column generated by an older expression (no Han spacing) is dropped and
        re-added: Postgres cannot ALTER a generated column's expression."""
        if not self.is_postgres:
            return
        with self.engine.begin() as conn:
            for table, _source, column, index in SEARCH_VECTOR_COLUMNS:
                current = conn.execute(
                    text(_GENERATION_EXPRESSION_SQL), {"table": table, "column": column}
                ).scalar()
                if current is not None and HAN_CHARS not in current:
                    for ddl in drop_column_ddl(table, column, index):
                        conn.execute(text(ddl))
            for ddl in _SEARCH_VECTOR_DDL + _OFFLOADED_VECTOR_DDL:
                conn.execute(text(ddl))

    def _ensure_postgres_task_notify(self):
        """Install the cross-process SSE trigger on every PostgreSQL startup."""

        from .task_notify import install_task_notify

        with self.engine.begin() as conn:
            install_task_notify(conn)

    def drop_tables(self):
        """Drop all database tables. Use with caution!"""
        Base.metadata.drop_all(bind=self.engine)
        logger.info("Database tables dropped from: %s", masked_database_url(self.database_url))

    def get_session(self) -> Session:
        """Get a new database session."""
        return self.SessionLocal()

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        """Context manager for database sessions (auto-commit / rollback)."""
        session = self.SessionLocal()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def seed_sequences(self):
        """Seed the id_sequences table after tables are created."""
        from .id_generator import IdGenerator

        with self.session() as session:
            IdGenerator.seed_sequences(session)
        print("ID sequences seeded.")


# ── Global singleton ───────────────────────────────────────────────

_db_manager = None


def get_db_manager(database_url: str = None) -> DatabaseManager:
    """Get or create global database manager instance."""
    global _db_manager
    if _db_manager is None or (database_url and database_url != _db_manager.database_url):
        _db_manager = DatabaseManager(database_url)
    return _db_manager


def init_database(database_url: str = None):
    """Initialize database — create tables + seed sequences."""
    db_manager = get_db_manager(database_url)
    db_manager.create_tables()
    db_manager.seed_sequences()


def get_session() -> Session:
    """Get a new database session from global manager."""
    return get_db_manager().get_session()


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    """Context manager using global manager."""
    with get_db_manager().session() as session:
        yield session
