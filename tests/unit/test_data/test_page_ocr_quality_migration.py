"""Alembic 012 adds the nullable pages.ocr_quality column after 011."""

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock, patch

from data.db_models import Page

_VERSIONS = Path(__file__).resolve().parents[3] / "alembic" / "versions"


def _load():
    spec = importlib.util.spec_from_file_location("m012", _VERSIONS / "012_page_ocr_quality.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.op = MagicMock()
    return module


def _columns(names):
    insp = MagicMock()
    insp.get_columns.return_value = [{"name": n} for n in names]
    return insp


def test_follows_011():
    module = _load()
    assert module.revision == "012_page_ocr_quality"
    assert module.down_revision == "011_search_chunks"


def test_upgrade_adds_a_nullable_column():
    module = _load()
    with patch.object(module.sa, "inspect", return_value=_columns(["id", "page_type"])):
        module.upgrade()

    (table, column), _ = module.op.add_column.call_args
    assert table == "pages"
    assert column.name == "ocr_quality"
    assert column.nullable is True


def test_upgrade_keeps_a_column_created_at_startup():
    module = _load()
    with patch.object(module.sa, "inspect", return_value=_columns(["id", "ocr_quality"])):
        module.upgrade()

    module.op.add_column.assert_not_called()


def test_downgrade_drops_the_column():
    module = _load()
    module.downgrade()
    module.op.drop_column.assert_called_once_with("pages", "ocr_quality")


def test_orm_column_is_nullable():
    assert Page.__table__.c.ocr_quality.nullable is True
