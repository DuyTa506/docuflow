"""Cache objects idle for CACHE_ARCHIVE_DAYS move to a .tar.gz on the HDD and come back
on first read.

NVMe holds ~1 MB of page images, crops, export backgrounds and built exports per page;
originals, text and trees stay. A miss on an archived document's cache key restores
the whole document before the read goes on, so no reader has to know.
"""

from datetime import datetime, timedelta, timezone

import pytest

from services import cache_archive
from services.cache_archive import (
    archive_document,
    cache_doc_id,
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
CACHE = {k for k in DOC if "/pages/" in k or "/crops/" in k or "/export_bg/" in k
         or "/exports/" in k or "/TR_1/" in k}


@pytest.fixture
def archive_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(cache_archive.settings, "cache_archive_dir", str(tmp_path))
    return tmp_path


class TestWhatCounts:
    @pytest.mark.parametrize("key", sorted(CACHE))
    def test_cache_keys(self, key):
        assert cache_doc_id(key) == "DOC_1"

    @pytest.mark.parametrize("key", sorted(set(DOC) - CACHE))
    def test_originals_text_trees_and_translation_files_stay(self, key):
        assert cache_doc_id(key) is None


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
        storage = FakeStorage({"documents/DOC_1/original/book.pdf": b"x"})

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

    def test_object_storage_exists_restores_then_answers(self, monkeypatch):
        from minio.error import S3Error

        from services.object_storage import ObjectStorage

        present = set()

        class Client:
            def stat_object(self, bucket, key):
                if key not in present:
                    raise S3Error("NoSuchKey", "missing", key, "r", "h", None)

        storage = ObjectStorage.__new__(ObjectStorage)
        storage._client, storage.bucket = Client(), "b"
        key = "documents/DOC_1/pages/0001.jpg"
        monkeypatch.setattr(cache_archive, "restore_for_key", lambda s, k: present.add(k) or True)

        assert storage.exists(key) is True


class TestWhichDocumentsAreStale:
    def test_idle_cache_is_stale_recent_or_busy_is_not(self):
        old, new = NOW - timedelta(days=4), NOW - timedelta(hours=5)
        objects = [
            ("documents/DOC_1/pages/0001.jpg", old),
            ("documents/DOC_1/exports/a.pdf", old),
            ("documents/DOC_2/pages/0001.jpg", old),
            ("documents/DOC_2/exports/a.pdf", new),  # touched today
            ("documents/DOC_3/pages/0001.jpg", old),  # task running
            ("documents/DOC_4/original/x.pdf", old),  # no cache at all
        ]

        stale = stale_documents(objects, cutoff=NOW - timedelta(days=3), busy={"DOC_3"})

        assert stale == ["DOC_1"]
