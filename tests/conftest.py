"""
Pytest configuration and global fixtures.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("DOCUFLOW_PROD", "0")

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.db_models import Base


@pytest.fixture(autouse=True)
def no_live_temporal(monkeypatch):
    """Refuse to let a unit test reach the developer's real Temporal server.

    `TestDeleteDocument::test_success_returns_204` patched the cascade but not
    `terminate_document_workflows`, so on a machine with the stack up a plain
    `pytest` run connected to localhost:7233 and terminated whatever was
    running under `extraction-DOC_001` — reason "Document deleted", on a
    document nobody had deleted. It cost a 761-page extraction 19 minutes in.

    Failing loudly here is the point: a unit test that wants this call must
    say so by patching it.
    """

    async def _refuse(*args, **kwargs):
        raise RuntimeError(
            "A unit test tried to connect to the real Temporal server. "
            "Patch the workflow call instead — see tests/conftest.py."
        )

    monkeypatch.setattr(
        "services.pipeline.temporal_client.get_temporal_client", _refuse, raising=False
    )


@pytest.fixture(scope="session")
def _unit_db_manager(tmp_path_factory):
    from data.database import DatabaseManager

    manager = DatabaseManager(f"sqlite:///{tmp_path_factory.mktemp('db') / 'unit.db'}")
    Base.metadata.create_all(manager.engine)
    return manager


@pytest.fixture(autouse=True)
def no_live_database(monkeypatch, _unit_db_manager):
    """Point the global DB manager at an empty SQLite file, never the real Postgres.

    Stages read the latest tree through `get_db_manager()`, so 17 unit tests
    queried the developer's live database for DOC_001 — passing or failing on
    whatever it held (and on the .env password). A test that needs rows must
    create them; one that needs a different manager patches `get_db_manager`.
    """
    monkeypatch.setattr("data.database._db_manager", _unit_db_manager)


@pytest.fixture(scope="session")
def test_db_engine():
    """Create in-memory SQLite engine for tests."""
    engine = create_engine("sqlite:///:memory:", echo=False)
    Base.metadata.create_all(engine)
    yield engine
    Base.metadata.drop_all(engine)


@pytest.fixture
def test_db_session(test_db_engine):
    """Create fresh database session for each test."""
    Session = sessionmaker(bind=test_db_engine)
    session = Session()

    yield session

    # Rollback any uncommitted changes and close
    session.rollback()
    session.close()


@pytest.fixture
def temp_dir(tmp_path):
    """Provide temporary directory for test files."""
    return tmp_path


@pytest.fixture
def sample_image_path(temp_dir):
    """Create a sample test image."""
    from PIL import Image

    img_path = temp_dir / "test_image.png"
    img = Image.new("RGB", (800, 600), color="white")
    img.save(img_path)

    return str(img_path)


@pytest.fixture
def sample_base64_image():
    """Provide base64 encoded sample image."""
    import base64
    from io import BytesIO

    from PIL import Image

    img = Image.new("RGB", (100, 100), color="blue")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()
