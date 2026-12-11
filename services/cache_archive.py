"""Move an idle document's files from MinIO (NVMe) to one .tar.gz on the HDD, and back.

Everything bulky moves: the original, page images, crops, export backgrounds, built
exports and translation files (~300 MB per book). Only text and trees stay — a few MB
that search and the digest read without touching the archive.

``scripts/archive_cache.py`` archives documents whose files have not been changed or
read for ``CACHE_ARCHIVE_DAYS``. Nothing in the DB records reads, so ``note_read``
touches ``documents/<doc>/last_access`` (outside the archived folders) on reads, at
most hourly per process. ``ObjectStorage`` calls ``restore_for_key`` on a miss, so the
first read of an archived document brings all of it back (seconds per book), and
before a delete, so a stale archived copy cannot reappear later.
Disabled while ``CACHE_ARCHIVE_DIR`` is empty.
"""

from __future__ import annotations

import fcntl
import io
import logging
import mimetypes
import os
import re
import tarfile
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

from config.settings import settings
from utils.storage_keys import access_marker_key

logger = logging.getLogger(__name__)

# Also matches the bare prefixes delete_prefix() is called with.
_ARCHIVED_KEY_RE = re.compile(
    r"^documents/(?P<doc>[^/]+)/(?:original|pages|crops|export_bg|exports|translations)/"
)
_DOCUMENT_PREFIX_RE = re.compile(r"^documents/(?P<doc>[^/]+)/?$")
_ACCESS_MARKER_RE = re.compile(r"^documents/(?P<doc>[^/]+)/last_access$")

# Per process: doc_id -> time.monotonic() of its last marker touch.
_ACCESS_NOTE_INTERVAL_S = 3600
_last_access_note: dict[str, float] = {}

# Restore: parallel PUTs (the MinIO client pools 10 connections), and at most this
# much tar data read out and not yet in MinIO (one larger object still goes alone).
_RESTORE_WORKERS = 8
_RESTORE_MAX_INFLIGHT_BYTES = 256 * 1024 * 1024

# The document this task is archiving right now: its own deletes must not restore it.
_archiving: ContextVar[Optional[str]] = ContextVar("archiving_document", default=None)


def archived_doc_id(key: str) -> Optional[str]:
    """The document whose archive may hold this key, or None for what never moves."""
    m = _ARCHIVED_KEY_RE.match(key or "")
    return m.group("doc") if m else None


def _archive_file(doc_id: str) -> Optional[Path]:
    root = settings.cache_archive_dir
    return Path(root) / f"{doc_id}.tar.gz" if root else None


@contextmanager
def _doc_lock(doc_id: str):
    """One archive/restore per document at a time, across API and worker processes."""
    path = Path(tempfile.gettempdir()) / f"docuflow-archive-{doc_id}.lock"
    with open(path, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _restore(storage, doc_id: str, path: Path) -> int:
    """Stream the tar into MinIO with parallel PUTs. All or nothing: if any PUT fails,
    what this call put is deleted again and the archive stays for the next try."""
    present = set(storage.list_keys(f"documents/{doc_id}/"))
    submitted: list[str] = []
    budget = threading.Condition()
    inflight = [0]  # bytes read out of the tar, not yet in MinIO
    failed = threading.Event()

    def put(key: str, data: bytes) -> None:
        try:
            ctype = mimetypes.guess_type(key)[0] or "application/octet-stream"
            storage.put_bytes(key, data, content_type=ctype)
        except BaseException:
            failed.set()
            raise
        finally:
            with budget:
                inflight[0] -= len(data)
                budget.notify_all()

    try:
        futures = []
        with ThreadPoolExecutor(_RESTORE_WORKERS, thread_name_prefix="archive-restore") as pool:
            with tarfile.open(path, "r|gz") as tar:
                for member in tar:
                    if failed.is_set():
                        break
                    if not member.isfile():
                        continue
                    key = f"documents/{doc_id}/{member.name}"
                    if key in present:  # written after archiving — newer than ours
                        continue
                    with budget:
                        budget.wait_for(
                            lambda: not inflight[0]
                            or inflight[0] + member.size <= _RESTORE_MAX_INFLIGHT_BYTES
                        )
                        inflight[0] += member.size
                    data = tar.extractfile(member).read()
                    submitted.append(key)
                    futures.append(pool.submit(put, key, data))
        for future in futures:
            future.result()
    except BaseException:
        logger.exception("Restore of %s from %s failed; removing what came back", doc_id, path)
        _remove_partial(storage, doc_id, submitted)
        raise
    path.unlink()
    return len(submitted)


def _remove_partial(storage, doc_id: str, keys: list[str]) -> None:
    """Undo a failed restore. Runs under the document lock, so ObjectStorage.delete must
    not try to restore this document first."""
    token = _archiving.set(doc_id)
    try:
        for key in keys:
            try:
                storage.delete(key)
            except Exception:
                logger.warning("Could not remove %s after a failed restore", key, exc_info=True)
    finally:
        _archiving.reset(token)


def restore_document(storage, doc_id: str) -> int:
    """Put an archived document's files back into MinIO; returns objects restored."""
    path = _archive_file(doc_id)
    if path is None:
        return 0
    with _doc_lock(doc_id):
        if not path.exists():
            return 0
        restored = _restore(storage, doc_id, path)
    logger.info("Restored %d objects of %s from %s", restored, doc_id, path)
    return restored


def restore_for_key(storage, key: str) -> bool:
    """Restore the key's document if it is archived. True if anything came back."""
    doc_id = archived_doc_id(key)
    if not doc_id or doc_id == _archiving.get():
        return False
    path = _archive_file(doc_id)
    if path is None or not path.exists():
        return False
    return restore_document(storage, doc_id) > 0


def before_delete_prefix(storage, prefix: str) -> None:
    """Deleting a whole document drops its archive; deleting part of it restores first."""
    m = _DOCUMENT_PREFIX_RE.match(prefix or "")
    if not m:
        restore_for_key(storage, prefix)
        return
    path = _archive_file(m.group("doc"))
    if path is not None:
        with _doc_lock(m.group("doc")):
            path.unlink(missing_ok=True)


def archive_document(storage, doc_id: str) -> int:
    """Move a document's files into its .tar.gz; returns objects archived."""
    path = _archive_file(doc_id)
    if path is None:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    token = _archiving.set(doc_id)
    try:
        with _doc_lock(doc_id):
            if path.exists():  # an earlier archive: fold it in so one file holds everything
                _restore(storage, doc_id, path)
            prefix = f"documents/{doc_id}/"
            keys = [k for k in storage.list_keys(prefix) if archived_doc_id(k)]
            if not keys:
                return 0
            part = path.with_name(path.name + ".part")
            # JPEG/PDF barely compress; level 3 keeps the CPU cost low.
            with open(part, "wb") as raw:
                with tarfile.open(fileobj=raw, mode="w:gz", compresslevel=3) as tar:
                    for key in keys:
                        data = storage.get_bytes(key)
                        info = tarfile.TarInfo(key[len(prefix) :])
                        info.size = len(data)
                        tar.addfile(info, io.BytesIO(data))
                raw.flush()
                os.fsync(raw.fileno())
            with tarfile.open(part, "r:gz") as tar:  # read it all back before deleting
                if sum(1 for m in tar if m.isfile()) != len(keys):
                    part.unlink()
                    raise RuntimeError(f"Archive of {doc_id} is incomplete; MinIO left as is")
            os.replace(part, path)
            for key in keys:
                storage.delete(key)
    finally:
        _archiving.reset(token)
    logger.info("Archived %d objects of %s to %s", len(keys), doc_id, path)
    return len(keys)


def note_read(storage, key: str) -> None:
    """Record a read of an archivable file: touch the document's access marker.

    At most once an hour per document and process; never fails the read."""
    doc_id = archived_doc_id(key)
    if not doc_id or doc_id == _archiving.get():
        return
    now = time.monotonic()
    last = _last_access_note.get(doc_id)
    if last is not None and now - last < _ACCESS_NOTE_INTERVAL_S:
        return
    _last_access_note[doc_id] = now
    try:
        storage.put_bytes(access_marker_key(doc_id), b"", content_type="text/plain")
    except Exception:
        logger.warning("Could not note a read of %s", doc_id, exc_info=True)


def stale_documents(
    objects: Iterable[tuple[str, datetime]], *, cutoff: datetime, busy: set[str]
) -> list[str]:
    """Documents with archivable files, none of them changed and the document not read
    (its access marker) since ``cutoff``, and no task using it."""
    newest: dict[str, datetime] = {}
    has_files: set[str] = set()
    for key, modified in objects:
        doc_id = archived_doc_id(key)
        if doc_id:
            has_files.add(doc_id)
        else:
            m = _ACCESS_MARKER_RE.match(key or "")
            doc_id = m.group("doc") if m else None
        if doc_id and (doc_id not in newest or modified > newest[doc_id]):
            newest[doc_id] = modified
    return sorted(d for d, t in newest.items() if d in has_files and t < cutoff and d not in busy)
