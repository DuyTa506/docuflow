"""scripts/warm_exports.py: list (default) or build missing current-version exports."""

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest

from config.settings import settings
from core.pdf_render.geometry import RENDERER_VERSION
from data.database import session_scope
from data.db_models import Document, Task
from services.export_service import WarmTarget

ROOT = Path(__file__).resolve().parents[3]
V = RENDERER_VERSION


def _ocr_pdf(doc):
    e = f"documents/{doc}/exports"
    return WarmTarget(
        kind="ocr_pdf",
        fmt="pdf",
        key=f"{e}/ocr_layout_facsimile_{V}.pdf",
        alt_keys=(f"{e}/ocr_layout_reflow_{V}.pdf",),
        content_type="ocr",
    )


def _ocr_docx(doc):
    return WarmTarget(
        kind="ocr_docx",
        fmt="docx",
        key=f"documents/{doc}/exports/ocr_spatial.docx",
        content_type="ocr",
    )


def _tr_pdf(doc):
    t = f"documents/{doc}/translations/TR_{doc}"
    return WarmTarget(
        kind="translation_pdf",
        fmt="pdf",
        key=f"{t}.{V}.layout.pdf",
        alt_keys=(f"{t}.{V}.reflow.pdf",),
        translation_id=f"TR_{doc}",
    )


DOCS = {"DOC_S1": 10, "DOC_S2": 2, "DOC_S3": 5, "DOC_S4": 5}
OBJECTS = {
    "documents/DOC_S1/exports/ocr_spatial.docx": 50,
    "documents/DOC_S1/exports/ocr_layout_facsimile_v3.pdf": 700,  # an older version
    f"documents/DOC_S1/translations/TR_DOC_S1.{V}.layout.pdf": 1000,  # 100 B/page
    "documents/DOC_S2/exports/ocr_spatial.docx": 10,
    "documents/DOC_S3/exports/ocr_spatial.docx": 10,
}


class _Storage:
    def __init__(self):
        self.objects = dict(OBJECTS)
        self.touched = []

    def list_keys(self, prefix=""):
        self.touched.append(prefix)
        return [k for k in sorted(self.objects) if k.startswith(prefix)]

    def stat_size(self, key):
        self.touched.append(key)
        return self.objects[key]

    def exists(self, key):
        self.touched.append(key)
        return key in self.objects


class _Exports:
    def __init__(self, storage):
        self.storage = storage
        self.built = []
        self.put = []

    def warm_targets(self, db, doc):
        if doc.id not in DOCS:
            return []
        return [_ocr_docx(doc.id), _ocr_pdf(doc.id), _tr_pdf(doc.id)]

    def build_warm_target(self, db, doc, target):
        self.built.append(target.key)
        return target.key, "application/pdf", b"x"

    def put_export_if_absent(self, key, data, *, content_type):
        self.put.append(key)
        self.storage.objects[key] = len(data)
        return True


@pytest.fixture(autouse=True)
def _rows():  # function scope: the unit DB is patched in per test
    with session_scope() as db:
        for doc_id, pages in DOCS.items():
            if db.get(Document, doc_id) is None:
                db.add(
                    Document(
                        id=doc_id,
                        title=doc_id,
                        format="pdf",
                        total_pages=pages,
                        processing_status="EXTRACTED",
                    )
                )
        db.flush()
        if db.get(Task, "TASK_S4") is None:
            db.add(Task(id="TASK_S4", document_id="DOC_S4", task_type="OCR", status="RUNNING"))


@pytest.fixture
def script(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location(
        "warm_exports", ROOT / "scripts" / "warm_exports.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(settings, "cache_archive_dir", str(tmp_path))
    (tmp_path / "DOC_S3.tar.gz").write_bytes(b"archived")
    mod.priority_calls = []
    monkeypatch.setattr(mod, "lower_priority", lambda: mod.priority_calls.append(1))
    return mod


def _run(script, monkeypatch, argv):
    storage = _Storage()
    exports = _Exports(storage)
    monkeypatch.setattr(script, "get_object_storage", lambda: storage)
    monkeypatch.setattr(script, "export_service", exports)
    rc = script.main(argv)
    return rc, storage, exports


def test_dry_run_is_the_default_and_lists_missing_with_estimated_size(script, monkeypatch, capsys):
    rc, storage, exports = _run(script, monkeypatch, [])
    out = capsys.readouterr().out

    assert rc == 0
    assert exports.built == [] and exports.put == []
    assert script.priority_calls == []
    assert "dry run" in out.lower()
    assert _ocr_pdf("DOC_S1").key in out
    assert _ocr_pdf("DOC_S2").key in out
    assert _tr_pdf("DOC_S2").key in out
    assert _tr_pdf("DOC_S1").key not in out  # present
    assert _ocr_docx("DOC_S1").key not in out  # present
    # DOC_S1 ocr_pdf: its v3 copy (700 B); DOC_S2: 2 pages x 100 B/page, twice.
    assert "700 B" in out and "200 B" in out
    assert "1.1 KB" in out


def test_archived_documents_are_skipped_without_touching_their_objects(script, monkeypatch, capsys):
    _rc, storage, _exports = _run(script, monkeypatch, [])
    out = capsys.readouterr().out
    assert "DOC_S3" in out and "archived" in out
    assert not [k for k in storage.touched if "DOC_S3" in k]


def test_documents_with_a_running_task_are_skipped(script, monkeypatch, capsys):
    _rc, _storage, exports = _run(script, monkeypatch, ["--apply"])
    out = capsys.readouterr().out
    assert "DOC_S4" in out and "busy" in out
    assert not [k for k in exports.built if "DOC_S4" in k]


def test_apply_builds_only_what_is_missing_at_low_priority(script, monkeypatch):
    rc, _storage, exports = _run(script, monkeypatch, ["--apply"])
    assert rc == 0
    assert script.priority_calls == [1]
    expected = [_ocr_pdf("DOC_S1").key, _ocr_pdf("DOC_S2").key, _tr_pdf("DOC_S2").key]
    assert sorted(exports.built) == sorted(expected)
    assert sorted(exports.put) == sorted(expected)


def test_apply_doc_restricts_to_one_document(script, monkeypatch):
    _rc, _storage, exports = _run(script, monkeypatch, ["--apply", "--doc", "DOC_S2"])
    assert sorted(exports.built) == sorted([_ocr_pdf("DOC_S2").key, _tr_pdf("DOC_S2").key])


def test_an_alternate_key_counts_as_present(script, monkeypatch):
    OBJECTS[f"documents/DOC_S2/exports/ocr_layout_reflow_{V}.pdf"] = 5
    try:
        _rc, _storage, exports = _run(script, monkeypatch, ["--apply", "--doc", "DOC_S2"])
    finally:
        del OBJECTS[f"documents/DOC_S2/exports/ocr_layout_reflow_{V}.pdf"]
    assert exports.built == [_tr_pdf("DOC_S2").key]


def test_a_build_whose_source_changed_meanwhile_is_discarded(script, monkeypatch):
    stamps = iter([("EXTRACTED", datetime(2026, 1, 1)), ("EXTRACTED", datetime(2026, 1, 2))])
    monkeypatch.setattr(script, "source_stamp", lambda db, doc_id, target: next(stamps))
    rc, _storage, exports = _run(script, monkeypatch, ["--apply", "--doc", "DOC_S1"])
    assert exports.built == [_ocr_pdf("DOC_S1").key]
    assert exports.put == []
    assert rc == 0


def test_a_failed_build_does_not_stop_the_rest_and_fails_the_run(script, monkeypatch):
    storage = _Storage()
    exports = _Exports(storage)

    def boom(db, doc, target):
        exports.built.append(target.key)
        if target.kind == "ocr_pdf":
            raise RuntimeError("render failed")
        return target.key, "application/pdf", b"x"

    exports.build_warm_target = boom
    monkeypatch.setattr(script, "get_object_storage", lambda: storage)
    monkeypatch.setattr(script, "export_service", exports)
    rc = script.main(["--apply", "--doc", "DOC_S2"])
    assert rc == 1
    assert exports.put == [_tr_pdf("DOC_S2").key]
