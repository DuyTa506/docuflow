"""Document files idle for CACHE_ARCHIVE_DAYS move to a .tar.gz on the HDD and come
back on first read.

NVMe (238 GB) held ~300 MB per book: original, page images, crops, export backgrounds,
built exports, translation files. All of it moves; only text and trees (a few MB,
read by search and the digest) stay. A miss on an archived document's key restores
the whole document before the read goes on, so no reader has to know.
"""

import threading
import time
from datetime import datetime, timedelta, timezone

import pytest

from services import cache_archive
from services.cache_archive import (
    archive_document,
    archived_doc_id,
    restore_document,
    restore_for_key,
    stale_documents,
)

NOW = datetime(2026, 12, 10, tzinfo=timezone.utc)


class FakeStorage:
    """The four calls the archive uses, on a dict."""

    def __init__(self, objects=None):
        self.objects = dict(objects or {})

    def list_with_mtime(self, prefix=""):
        return [(k, NOW) for k in sorted(self.objects) if k.startswith(prefix)]

    def list_keys(self, prefix=""):
        return [k for k in sorted(self.objects) if k.startswith(prefix)]

    def get_bytes(self, key):
        return self.objects[key]

    def put_bytes(self, key, data, *, content_type="application/octet-stream"):
        self.objects[key] = data
        return key

    def delete(self, key):
        self.objects.pop(key, None)


DOC = {
    "documents/DOC_1/original/book.pdf": b"%PDF original",
    "documents/DOC_1/content/normalized.md": b"text",
    "documents/DOC_1/tree/latest.json": b"{}",
    "documents/DOC_1/translations/TR_1.docx": b"translated docx",
    "documents/DOC_1/pages/0001.jpg": b"page1",
    "documents/DOC_1/pages/0002.jpg": b"page2",
    "documents/DOC_1/crops/0001_0003.jpg": b"crop",
    "documents/DOC_1/export_bg/0001.jpg": b"bg",
    "documents/DOC_1/exports/ocr_spatial.docx": b"export",
    "documents/DOC_1/translations/TR_1/cache/ab.json": b"unit",
}
CACHE = {k for k in DOC if "/content/" not in k and "/tree/" not in k}


@pytest.fixture
def archive_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_archive.settings, "cache_archive_dir", str(tmp_path))
    return tmp_path


class TestWhatCounts:
    @pytest.mark.parametrize("key", sorted(CACHE))
    def test_files_that_move(self, key):
        assert archived_doc_id(key) == "DOC_1"

    @pytest.mark.parametrize("key", sorted(set(DOC) - CACHE))
    def test_text_and_trees_stay(self, key):
        assert archived_doc_id(key) is None


class TestArchiveAndRestore:
    def test_archive_moves_only_cache_objects_to_one_file(self, archive_dir):
        storage = FakeStorage(DOC)

        assert archive_document(storage, "DOC_1") == len(CACHE)

        assert set(storage.objects) == set(DOC) - CACHE
        assert (archive_dir / "DOC_1.tar.gz").exists()

    def test_restore_brings_back_every_byte_and_drops_the_file(self, archive_dir):
        storage = FakeStorage(DOC)
        archive_document(storage, "DOC_1")

        assert restore_document(storage, "DOC_1") == len(CACHE)

        assert storage.objects == DOC
        assert not (archive_dir / "DOC_1.tar.gz").exists()

    def test_restore_never_overwrites_an_object_written_after_archiving(self, archive_dir):
        storage = FakeStorage(DOC)
        archive_document(storage, "DOC_1")
        storage.objects["documents/DOC_1/pages/0001.jpg"] = b"re-OCR"

        restore_document(storage, "DOC_1")

        assert storage.objects["documents/DOC_1/pages/0001.jpg"] == b"re-OCR"

    def test_archiving_twice_keeps_both_rounds(self, archive_dir):
        storage = FakeStorage(DOC)
        archive_document(storage, "DOC_1")
        storage.objects["documents/DOC_1/exports/new.pdf"] = b"new"

        archive_document(storage, "DOC_1")
        restore_document(storage, "DOC_1")

        assert storage.objects == {**DOC, "documents/DOC_1/exports/new.pdf": b"new"}

    def test_nothing_to_archive_writes_no_file(self, archive_dir):
        storage = FakeStorage({"documents/DOC_1/content/normalized.md": b"x"})

        assert archive_document(storage, "DOC_1") == 0
        assert not list(archive_dir.iterdir())


class TestRestoreOnMiss:
    def test_a_miss_on_an_archived_document_restores_it(self, archive_dir):
        storage = FakeStorage(DOC)
        archive_document(storage, "DOC_1")

        assert restore_for_key(storage, "documents/DOC_1/pages/0002.jpg") is True
        assert storage.objects["documents/DOC_1/pages/0002.jpg"] == b"page2"

    def test_a_miss_with_no_archive_is_just_a_miss(self, archive_dir):
        assert restore_for_key(FakeStorage(), "documents/DOC_1/exports/never.pdf") is False

    def test_disabled_without_an_archive_dir(self, monkeypatch):
        monkeypatch.setattr(cache_archive.settings, "cache_archive_dir", "")
        assert restore_for_key(FakeStorage(), "documents/DOC_1/pages/0001.jpg") is False



class _Response:
    def __init__(self, data):
        self._data, self._pos = data, 0

    def read(self, n=-1):
        end = len(self._data) if n is None or n < 0 else self._pos + n
        chunk, self._pos = self._data[self._pos:end], min(end, len(self._data))
        return chunk

    def close(self):
        pass

    def release_conn(self):
        pass


class _Client:
    """A MinIO client on a dict."""

    def __init__(self, objects):
        self.objects = dict(objects)

    def _need(self, key):
        from minio.error import S3Error

        if key not in self.objects:
            raise S3Error("NoSuchKey", "missing", key, "r", "h", None)

    def stat_object(self, bucket, key):
        self._need(key)
        return type("Stat", (), {"size": len(self.objects[key])})()

    def get_object(self, bucket, key, **kwargs):
        self._need(key)
        return _Response(self.objects[key])

    def put_object(self, bucket, key, stream, length, content_type=None):
        self.objects[key] = stream.read()

    def remove_object(self, bucket, key):
        self.objects.pop(key, None)

    def list_objects(self, bucket, prefix="", recursive=True):
        return [
            type("Obj", (), {"object_name": k, "last_modified": NOW})()
            for k in sorted(self.objects)
            if k.startswith(prefix)
        ]


@pytest.fixture
def archived(archive_dir):
    """A real ObjectStorage (fake client) whose DOC_1 has been archived."""
    from services.object_storage import ObjectStorage

    storage = ObjectStorage.__new__(ObjectStorage)
    storage._client, storage.bucket = _Client(DOC), "b"
    assert archive_document(storage, "DOC_1") == len(CACHE)
    assert set(storage._client.objects) == set(DOC) - CACHE
    return storage


class TestObjectStorageHidesTheArchive:
    ORIGINAL = "documents/DOC_1/original/book.pdf"
    EXPORT = "documents/DOC_1/exports/ocr_spatial.docx"

    def test_exists(self, archived):
        assert archived.exists(self.ORIGINAL) is True
        assert archived.exists("documents/DOC_1/exports/never_built.pdf") is False

    def test_get_bytes(self, archived):
        assert archived.get_bytes(self.ORIGINAL) == b"%PDF original"

    def test_stat_size(self, archived):
        assert archived.stat_size(self.ORIGINAL) == len(b"%PDF original")

    def test_streams(self, archived, archive_dir):
        assert b"".join(archived.iter_stream(self.ORIGINAL)) == b"%PDF original"
        archive_document(archived, "DOC_1")
        assert archived.get_stream(self.ORIGINAL).read() == b"%PDF original"

    def test_a_deleted_export_does_not_come_back_from_the_archive(self, archived):
        """Text upload on an archived book invalidates its exports: the archived copy
        must go too, or the next download serves the export of the old text."""
        archived.delete(self.EXPORT)

        assert archived.exists(self.EXPORT) is False
        assert archived.exists(self.ORIGINAL) is True

    def test_a_deleted_prefix_does_not_come_back_either(self, archived):
        archived.delete_prefix("documents/DOC_1/exports/")

        assert archived.exists(self.EXPORT) is False
        assert archived.exists("documents/DOC_1/pages/0001.jpg") is True

    def test_deleting_the_document_drops_its_archive(self, archived, archive_dir):
        """Ids get reused: a leftover archive would restore into the next DOC_1."""
        archived.delete_prefix("documents/DOC_1/")

        assert not list(archive_dir.glob("DOC_1*"))
        assert archived.list_keys("documents/DOC_1/") == []


BOOK = {f"documents/DOC_1/pages/{i:04d}.jpg": bytes([i % 256]) * (100 + i) for i in range(60)}


class _SlowStorage(FakeStorage):
    """PUTs take a moment and record how many overlap; the Nth one can fail."""

    def __init__(self, objects=None, *, fail_on=None):
        super().__init__(objects)
        self.fail_on, self.puts, self.running, self.max_running = fail_on, 0, 0, 0
        self._lock = threading.Lock()

    def put_bytes(self, key, data, *, content_type="application/octet-stream"):
        with self._lock:
            self.puts += 1
            n = self.puts
            self.running += 1
            self.max_running = max(self.max_running, self.running)
        try:
            time.sleep(0.01)
            if n == self.fail_on:
                raise OSError("MinIO went away")
            return super().put_bytes(key, data, content_type=content_type)
        finally:
            with self._lock:
                self.running -= 1


class TestFastRestore:
    """A book is 0.25-1.4 GB and thousands of objects on a slow HDD, restored inside
    the first request that misses: PUTs run in parallel, and a restore that fails
    half-way leaves nothing behind, so a half-restored book is never served."""

    def test_every_object_comes_back_with_puts_in_parallel(self, archive_dir):
        archive_document(FakeStorage(BOOK), "DOC_1")
        storage = _SlowStorage()

        assert restore_document(storage, "DOC_1") == len(BOOK)

        assert storage.objects == BOOK
        assert 1 < storage.max_running <= cache_archive._RESTORE_WORKERS
        assert not (archive_dir / "DOC_1.tar.gz").exists()

    def test_a_failed_put_leaves_no_partial_document_and_keeps_the_archive(self, archive_dir):
        archive_document(FakeStorage(BOOK), "DOC_1")
        storage = _SlowStorage({"documents/DOC_1/content/normalized.md": b"text"}, fail_on=25)

        with pytest.raises(OSError):
            restore_document(storage, "DOC_1")

        assert storage.objects == {"documents/DOC_1/content/normalized.md": b"text"}
        assert (archive_dir / "DOC_1.tar.gz").exists()
        storage.fail_on = None
        assert restore_document(storage, "DOC_1") == len(BOOK)
        assert storage.objects == {**BOOK, "documents/DOC_1/content/normalized.md": b"text"}

    def test_rollback_through_object_storage_does_not_restore_itself(self, archive_dir):
        """ObjectStorage.delete restores an archived document first; the rollback runs
        under the document lock, so that must not kick in (it would wait on itself)."""
        from services.object_storage import ObjectStorage

        archive_document(FakeStorage(BOOK), "DOC_1")
        client = _Client({})
        storage = ObjectStorage.__new__(ObjectStorage)
        storage._client, storage.bucket = client, "b"
        put, calls = client.put_object, []

        def flaky_put(bucket, key, stream, length, content_type=None):
            calls.append(key)
            if len(calls) == 30:
                raise OSError("MinIO went away")
            return put(bucket, key, stream, length, content_type)

        client.put_object = flaky_put
        errors = []
        worker = threading.Thread(
            target=lambda: errors.append(
                pytest.raises(OSError, restore_document, storage, "DOC_1")
            ),
            daemon=True,
        )
        worker.start()
        worker.join(10)

        assert not worker.is_alive(), "rollback deadlocked on the document lock"
        assert errors and client.objects == {}
        assert (archive_dir / "DOC_1.tar.gz").exists()

    def test_tar_data_held_in_memory_is_bounded(self, archive_dir, monkeypatch):
        """Objects wait for a free slot before their bytes leave the tar."""
        archive_document(FakeStorage(BOOK), "DOC_1")
        monkeypatch.setattr(cache_archive, "_RESTORE_MAX_INFLIGHT_BYTES", 400)
        storage = _SlowStorage()

        assert restore_document(storage, "DOC_1") == len(BOOK)
        assert storage.objects == BOOK
        assert storage.max_running <= 3  # pages are 100-159 bytes


class TestWhichDocumentsAreStale:
    def test_idle_cache_is_stale_recent_or_busy_is_not(self):
        old, new = NOW - timedelta(days=4), NOW - timedelta(hours=5)
        objects = [
            ("documents/DOC_1/pages/0001.jpg", old),
            ("documents/DOC_1/exports/a.pdf", old),
            ("documents/DOC_2/pages/0001.jpg", old),
            ("documents/DOC_2/exports/a.pdf", new),  # touched today
            ("documents/DOC_3/pages/0001.jpg", old),  # task running
            ("documents/DOC_4/content/normalized.md", old),  # nothing that moves
        ]

        stale = stale_documents(objects, cutoff=NOW - timedelta(days=3), busy={"DOC_3"})

        assert stale == ["DOC_1"]
