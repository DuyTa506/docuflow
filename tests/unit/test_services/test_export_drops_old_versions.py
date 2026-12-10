"""Storing an export drops the same export's other renderer versions."""

from services.export_service import ExportService

T = "documents/DOC_1/translations/TR_1"


class _Storage:
    def __init__(self, keys):
        self.objects = dict.fromkeys(keys, b"old")
        self.deleted = []

    def put_bytes(self, key, data, *, content_type="application/octet-stream"):
        self.objects[key] = data
        return key

    def list_keys(self, prefix=""):
        return [k for k in sorted(self.objects) if k.startswith(prefix)]

    def delete(self, key):
        self.deleted.append(key)
        self.objects.pop(key, None)


def _service(storage):
    svc = ExportService.__new__(ExportService)
    svc.storage = storage
    return svc


def test_put_export_deletes_older_versions_of_that_export_only():
    keep = [
        f"{T}.v9.reflow.pdf",
        f"{T}.v9.layout.quality.json",
        f"{T}.docx",
        f"{T}/cache/ab.json",
        "documents/DOC_1/translations/TR_2.v9.layout.pdf",
        "documents/DOC_1/original/book.pdf",
    ]
    storage = _Storage([f"{T}.v3.layout.pdf", f"{T}.v9.layout.pdf", *keep])

    _service(storage).put_export(f"{T}.v10.layout.pdf", b"new", content_type="application/pdf")

    assert sorted(storage.deleted) == [f"{T}.v3.layout.pdf", f"{T}.v9.layout.pdf"]
    assert storage.objects[f"{T}.v10.layout.pdf"] == b"new"
    assert all(k in storage.objects for k in keep)


def test_unversioned_export_deletes_nothing():
    storage = _Storage([f"{T}.v9.layout.pdf"])
    _service(storage).put_export(f"{T}.docx", b"new", content_type="application/x")
    assert storage.deleted == []


def test_a_failed_cleanup_does_not_fail_the_export():
    storage = _Storage([f"{T}.v9.layout.pdf"])

    def boom(key):
        raise RuntimeError("minio hiccup")

    storage.delete = boom
    key = _service(storage).put_export(f"{T}.v10.layout.pdf", b"n", content_type="application/pdf")
    assert key == f"{T}.v10.layout.pdf"
