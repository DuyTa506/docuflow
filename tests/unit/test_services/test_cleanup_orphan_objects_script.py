"""scripts/cleanup_orphan_objects.py: MinIO documents/<DOC_ID>/ prefixes with no DB row.

Dry run by default; --apply deletes through ObjectStorage (which also drops an HDD
archive), and re-checks the DB right before each delete.
"""

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location(
        "cleanup_orphan_objects", ROOT / "scripts" / "cleanup_orphan_objects.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def storage():
    objects = MagicMock()
    keys = {
        "documents/DOC_001/": ["documents/DOC_001/original/a.pdf"],
        "documents/DOC_038/": ["documents/DOC_038/pages/0001.jpg"],
        "documents/DOC_039/": ["documents/DOC_039/pages/0001.jpg"],
    }
    objects.list_keys.side_effect = lambda prefix="": (
        [k for ks in keys.values() for k in ks] if prefix == "documents/" else keys.get(prefix, [])
    )
    return objects


def _run(script, storage, argv, known=("DOC_001",)):
    with (
        patch("services.storage_lifecycle.get_object_storage", return_value=storage),
        patch.object(script, "get_object_storage", return_value=storage),
        patch("services.storage_lifecycle.list_document_ids", return_value=set(known)),
        patch.object(script, "document_exists", side_effect=lambda d: d in known),
    ):
        return script.main(argv)


def test_dry_run_is_the_default_and_deletes_nothing(script, storage, capsys):
    assert _run(script, storage, []) == 0
    out = capsys.readouterr().out
    assert "documents/DOC_038/" in out and "documents/DOC_039/" in out
    assert "DOC_001" not in out
    storage.delete_prefix.assert_not_called()


def test_explicit_dry_run_flag(script, storage):
    _run(script, storage, ["--dry-run"])
    storage.delete_prefix.assert_not_called()


def test_apply_deletes_each_orphan_prefix(script, storage):
    _run(script, storage, ["--apply"])
    deleted = sorted(c.args[0] for c in storage.delete_prefix.call_args_list)
    assert deleted == ["documents/DOC_038/", "documents/DOC_039/"]


def test_apply_skips_an_id_that_is_in_the_db_by_delete_time(script, storage):
    def exists(doc_id):
        return doc_id == "DOC_039"  # created between the listing and the delete

    with (
        patch("services.storage_lifecycle.get_object_storage", return_value=storage),
        patch.object(script, "get_object_storage", return_value=storage),
        patch("services.storage_lifecycle.list_document_ids", return_value={"DOC_001"}),
        patch.object(script, "document_exists", side_effect=exists),
    ):
        script.main(["--apply"])
    deleted = [c.args[0] for c in storage.delete_prefix.call_args_list]
    assert deleted == ["documents/DOC_038/"]
