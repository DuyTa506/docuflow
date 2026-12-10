"""scripts/cleanup_old_exports.py: list (default) or delete old-renderer-version exports."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
D = "documents/DOC_9"
CURRENT = [
    f"{D}/translations/TR.v10.layout.pdf",
    f"{D}/exports/ocr_layout_facsimile_v10.pdf",
]
STALE = {
    f"{D}/translations/TR.v3.layout.pdf": 300,
    f"{D}/translations/TR.v9.layout.quality.json": 9,
    f"{D}/exports/ocr_layout_facsimile_v3.pdf": 30,
}
OTHER = [
    f"{D}/original/book.pdf",
    f"{D}/pages/0001.jpg",
    f"{D}/crops/0001_0001.jpg",
    f"{D}/translations/TR/cache/aa.json",
]


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location(
        "cleanup_old_exports", ROOT / "scripts" / "cleanup_old_exports.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Storage:
    def __init__(self):
        self.objects = {k: 1 for k in CURRENT + OTHER}
        self.objects.update(STALE)
        self.deleted = []

    def list_keys(self, prefix=""):
        return [k for k in sorted(self.objects) if k.startswith(prefix)]

    def stat_size(self, key):
        return self.objects[key]

    def delete(self, key):
        self.deleted.append(key)
        self.objects.pop(key)


def _run(script, monkeypatch, argv):
    storage = _Storage()
    monkeypatch.setattr(script, "get_object_storage", lambda: storage)
    monkeypatch.setattr(script, "RENDERER_VERSION", "v10")
    script.main(argv)
    return storage


def test_dry_run_is_the_default_and_lists_sizes(script, monkeypatch, capsys):
    storage = _run(script, monkeypatch, [])
    out = capsys.readouterr().out
    assert storage.deleted == []
    for key in STALE:
        assert key in out
    assert "339" in out  # total bytes
    assert "dry run" in out.lower()


def test_apply_deletes_only_stale_versions(script, monkeypatch):
    storage = _run(script, monkeypatch, ["--apply"])
    assert sorted(storage.deleted) == sorted(STALE)
    assert all(k in storage.objects for k in CURRENT + OTHER)
