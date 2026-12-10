"""A document that is read stays out of the archive.

The idle check used object mtime only, so a book that people read but nobody
changed was archived every night after CACHE_ARCHIVE_DAYS and restored on the next
read, over and over. Nothing in the DB records reads (``documents.updated_at``
moves on writes only; tasks are writes), so ObjectStorage reads touch a tiny marker
object, ``documents/<doc>/last_access``, at most once an hour per process. The
marker lives outside the archived folders, so it never moves to the HDD itself.
"""

from datetime import datetime, timedelta, timezone

import pytest

from services import cache_archive
from services.cache_archive import archive_document, note_read, stale_documents
from utils.storage_keys import access_marker_key

NOW = datetime(2026, 12, 10, tzinfo=timezone.utc)
OLD, RECENT = NOW - timedelta(days=20), NOW - timedelta(hours=2)
CUTOFF = NOW - timedelta(days=14)


class _Storage:
    def __init__(self, objects=None):
        self.objects = dict(objects or {})
        self.puts = []

    def put_bytes(self, key, data, *, content_type="application/octet-stream"):
        self.puts.append(key)
        self.objects[key] = data
        return key

    def list_keys(self, prefix=""):
        return [k for k in sorted(self.objects) if k.startswith(prefix)]

    def get_bytes(self, key):
        return self.objects[key]

    def delete(self, key):
        self.objects.pop(key, None)


@pytest.fixture(autouse=True)
def _fresh_throttle(monkeypatch):
    monkeypatch.setattr(cache_archive, "_last_access_note", {})


def test_marker_key_is_never_archived():
    key = access_marker_key("DOC_1")
    assert key == "documents/DOC_1/last_access"
    assert cache_archive.archived_doc_id(key) is None


class TestStaleness:
    def test_recently_read_document_is_not_stale(self):
        objects = [
            ("documents/DOC_1/pages/0001.jpg", OLD),
            (access_marker_key("DOC_1"), RECENT),
            ("documents/DOC_2/pages/0001.jpg", OLD),
            (access_marker_key("DOC_2"), OLD),
        ]
        assert stale_documents(objects, cutoff=CUTOFF, busy=set()) == ["DOC_2"]

    def test_a_marker_alone_is_nothing_to_archive(self):
        objects = [(access_marker_key("DOC_3"), OLD)]
        assert stale_documents(objects, cutoff=CUTOFF, busy=set()) == []


class TestNoteRead:
    def test_reading_an_archivable_file_touches_the_marker(self):
        storage = _Storage()
        note_read(storage, "documents/DOC_1/translations/TR.v10.layout.pdf")
        assert storage.puts == [access_marker_key("DOC_1")]

    def test_at_most_once_an_hour(self, monkeypatch):
        storage = _Storage()
        clock = iter([1000.0, 1000.0 + 1800, 1000.0 + 3700])
        monkeypatch.setattr(cache_archive.time, "monotonic", lambda: next(clock))
        for _ in range(3):
            note_read(storage, "documents/DOC_1/pages/0001.jpg")
        assert storage.puts == [access_marker_key("DOC_1")] * 2

    def test_text_and_trees_do_not_count(self):
        """They never leave MinIO, so reading them says nothing about the bulky files."""
        storage = _Storage()
        note_read(storage, "documents/DOC_1/content/normalized.md")
        assert storage.puts == []

    def test_a_failed_touch_never_fails_the_read(self):
        class Broken(_Storage):
            def put_bytes(self, *a, **k):
                raise RuntimeError("minio down")

        note_read(Broken(), "documents/DOC_1/pages/0001.jpg")

    def test_archiving_reads_do_not_count(self, tmp_path, monkeypatch):
        monkeypatch.setattr(cache_archive.settings, "cache_archive_dir", str(tmp_path))
        storage = _Storage({"documents/DOC_1/pages/0001.jpg": b"p"})
        real_get = storage.get_bytes

        def get_and_note(key):
            note_read(storage, key)  # what ObjectStorage does on every read
            return real_get(key)

        storage.get_bytes = get_and_note
        archive_document(storage, "DOC_1")
        assert access_marker_key("DOC_1") not in storage.puts


def test_object_storage_reads_note_the_access(monkeypatch):
    from services.object_storage import ObjectStorage
    from tests.unit.test_services.test_cache_archive import _Client

    storage = ObjectStorage.__new__(ObjectStorage)
    storage._client, storage.bucket = _Client({"documents/DOC_1/pages/0001.jpg": b"p"}), "b"
    seen = []
    monkeypatch.setattr(cache_archive, "note_read", lambda s, key: seen.append(key))

    storage.get_bytes("documents/DOC_1/pages/0001.jpg")
    list(storage.iter_stream("documents/DOC_1/pages/0001.jpg"))

    assert seen == ["documents/DOC_1/pages/0001.jpg"] * 2
