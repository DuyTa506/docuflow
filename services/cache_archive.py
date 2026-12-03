"""Move idle per-document cache from MinIO (NVMe) to one .tar.gz on the HDD, and back.

Cache = everything a document can rebuild or re-render: page images, crops, export
backgrounds, built exports and the translation unit cache. Originals, text, trees and
the translation files themselves never leave MinIO.

``scripts/archive_cache.py`` archives documents whose cache has not changed for
``CACHE_ARCHIVE_DAYS``. ``ObjectStorage`` calls ``restore_for_key`` on a miss, so the
first read of an archived document brings all of it back (a few seconds per book).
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
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

from config.settings import settings

logger = logging.getLogger(__name__)

# documents/{doc}/pages|crops|export_bg|exports/…  or  documents/{doc}/translations/{tid}/…
_CACHE_KEY_RE = re.compile(
    r"^documents/(?P<doc>[^/]+)/(?:(?:pages|crops|export_bg|exports)/|translations/[^/]+/)"
)


def cache_doc_id(key: str) -> Optional[str]:
    """The document a cache key belongs to, or None for anything that must stay."""
    m = _CACHE_KEY_RE.match(key or "")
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
    """Put an archived document's cache back into MinIO; returns objects restored."""
    path = _archive_file(doc_id)
    if path is None:
        return 0
    with _doc_lock(doc_id):
        if not path.exists():
            return 0
        restored = _restore(storage, doc_id, path)
    logger.info("Restored %d cache objects of %s from %s", restored, doc_id, path)
    return restored


def restore_for_key(storage, key: str) -> bool:
    """On a miss: restore the key's document if it is archived. True if anything came back."""
    doc_id = cache_doc_id(key)
    path = _archive_file(doc_id) if doc_id else None
    if path is None or not path.exists():
        return False
    return restore_document(storage, doc_id) > 0


def archive_document(storage, doc_id: str) -> int:
    """Move a document's cache objects into its .tar.gz; returns objects archived."""
    path = _archive_file(doc_id)
    if path is None:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with _doc_lock(doc_id):
        if path.exists():  # an earlier archive: fold it in so one file holds everything
            _restore(storage, doc_id, path)
        keys = [k for k in storage.list_keys(f"documents/{doc_id}/") if cache_doc_id(k)]
        if not keys:
            return 0
        part = path.with_name(path.name + ".part")
        prefix = f"documents/{doc_id}/"
        # JPEG/PDF barely compress; level 3 keeps the CPU cost low.
        with open(part, "wb") as raw:
            with tarfile.open(fileobj=raw, mode="w:gz", compresslevel=3) as tar:
                for key in keys:
                    data = storage.get_bytes(key)
                    info = tarfile.TarInfo(key[len(prefix):])
                    info.size = len(data)
                    tar.addfile(info, io.BytesIO(data))
            raw.flush()
            os.fsync(raw.fileno())
        with tarfile.open(part, "r:gz") as tar:  # read it all back before deleting anything
            if sum(1 for m in tar if m.isfile()) != len(keys):
                part.unlink()
                raise RuntimeError(f"Archive of {doc_id} is incomplete; MinIO left as is")
        os.replace(part, path)
        for key in keys:
            storage.delete(key)
    logger.info("Archived %d cache objects of %s to %s", len(keys), doc_id, path)
    return len(keys)


def stale_documents(
    objects: Iterable[tuple[str, datetime]], *, cutoff: datetime, busy: set[str]
) -> list[str]:
    """Documents whose newest cache object predates ``cutoff`` and that no task is using."""
    newest: dict[str, datetime] = {}
    for key, modified in objects:
        doc_id = cache_doc_id(key)
        if doc_id and (doc_id not in newest or modified > newest[doc_id]):
            newest[doc_id] = modified
    return sorted(d for d, t in newest.items() if t < cutoff and d not in busy)
