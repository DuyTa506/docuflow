"""Move an idle document's files from MinIO (NVMe) to one .tar.gz on the HDD, and back.

Everything bulky moves: the original, page images, crops, export backgrounds, built
exports and translation files (~300 MB per book). Only text and trees stay — a few MB
that search and the digest read without touching the archive.

``scripts/archive_cache.py`` archives documents whose files have not changed for
``CACHE_ARCHIVE_DAYS``. ``ObjectStorage`` calls ``restore_for_key`` on a miss, so the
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
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

from config.settings import settings

logger = logging.getLogger(__name__)

# Also matches the bare prefixes delete_prefix() is called with.
_ARCHIVED_KEY_RE = re.compile(
    r"^documents/(?P<doc>[^/]+)/(?:original|pages|crops|export_bg|exports|translations)/"
)
_DOCUMENT_PREFIX_RE = re.compile(r"^documents/(?P<doc>[^/]+)/?$")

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
    present = set(storage.list_keys(f"documents/{doc_id}/"))
    restored = 0
    with tarfile.open(path, "r:gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            key = f"documents/{doc_id}/{member.name}"
            if key in present:  # written after archiving — newer than ours
                continue
            data = tar.extractfile(member).read()
            ctype = mimetypes.guess_type(key)[0] or "application/octet-stream"
            storage.put_bytes(key, data, content_type=ctype)
            restored += 1
    path.unlink()
    return restored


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


def stale_documents(
    objects: Iterable[tuple[str, datetime]], *, cutoff: datetime, busy: set[str]
) -> list[str]:
    """Documents whose newest archivable object predates ``cutoff`` and no task is using."""
    newest: dict[str, datetime] = {}
    for key, modified in objects:
        doc_id = archived_doc_id(key)
        if doc_id and (doc_id not in newest or modified > newest[doc_id]):
            newest[doc_id] = modified
    return sorted(d for d, t in newest.items() if t < cutoff and d not in busy)
