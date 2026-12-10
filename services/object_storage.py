"""MinIO / S3-compatible object storage wrapper."""

from __future__ import annotations

import mimetypes
import os
import tempfile
from datetime import datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from typing import BinaryIO, Iterator, Optional

from minio import Minio
from minio.error import S3Error

from config.settings import settings


class ObjectStorage:
    """Thin wrapper around the MinIO client."""

    def __init__(self) -> None:
        self._client = Minio(
            settings.minio_endpoint,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            secure=settings.minio_secure,
        )
        self.bucket = settings.minio_bucket

    def ensure_bucket(self) -> None:
        if not self._client.bucket_exists(self.bucket):
            self._client.make_bucket(self.bucket)

    def put_bytes(
        self,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> str:
        self._client.put_object(
            self.bucket,
            key,
            BytesIO(data),
            length=len(data),
            content_type=content_type,
        )
        return key

    def put_file(
        self,
        key: str,
        file_path: str,
        *,
        content_type: str | None = None,
        metadata: dict[str, str] | None = None,
    ) -> str:
        ct = content_type or mimetypes.guess_type(file_path)[0] or "application/octet-stream"
        self._client.fput_object(
            self.bucket,
            key,
            file_path,
            content_type=ct,
            metadata=metadata,
        )
        return key

    def _stat(self, key: str):
        """stat_object; a miss on an archived document restores it and asks again."""
        try:
            return self._client.stat_object(self.bucket, key)
        except S3Error:
            if not _restore_archived(self, key):
                raise
            return self._client.stat_object(self.bucket, key)

    def _open(self, key: str, **kwargs):
        """get_object, with the same restore-on-miss as ``_stat``; notes the read."""
        try:
            response = self._client.get_object(self.bucket, key, **kwargs)
        except S3Error:
            if not _restore_archived(self, key):
                raise
            response = self._client.get_object(self.bucket, key, **kwargs)
        _note_read(self, key)
        return response

    def exists(self, key: str) -> bool:
        if not key:
            return False
        try:
            self._stat(key)
            return True
        except S3Error:
            return False

    def get_bytes(self, key: str) -> bytes:
        response = self._open(key)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    def get_stream(self, key: str) -> BinaryIO:
        return self._open(key)

    def stat_size(self, key: str) -> int:
        return int(self._stat(key).size)

    def iter_stream(
        self,
        key: str,
        chunk_size: int = 64 * 1024,
        *,
        offset: int = 0,
        length: int | None = None,
    ) -> Iterator[bytes]:
        kwargs: dict = {}
        if offset:
            kwargs["offset"] = offset
        if length is not None:
            kwargs["length"] = length
        response = self._open(key, **kwargs)
        try:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                yield chunk
        finally:
            response.close()
            response.release_conn()

    def delete(self, key: str) -> None:
        if not key:
            return
        _restore_archived(self, key)  # else the archived copy comes back on the next read
        try:
            self._client.remove_object(self.bucket, key)
        except S3Error:
            pass

    def list_with_mtime(self, prefix: str = "") -> list[tuple[str, datetime]]:
        return [
            (obj.object_name, obj.last_modified)
            for obj in self._client.list_objects(self.bucket, prefix=prefix, recursive=True)
        ]

    def list_keys(self, prefix: str = "") -> list[str]:
        return [
            obj.object_name
            for obj in self._client.list_objects(self.bucket, prefix=prefix, recursive=True)
        ]

    def delete_prefix(self, prefix: str) -> None:
        if not prefix:
            return
        from services import cache_archive

        cache_archive.before_delete_prefix(self, prefix)
        for obj in self._client.list_objects(self.bucket, prefix=prefix, recursive=True):
            self._client.remove_object(self.bucket, obj.object_name)

    def materialize_to_temp(self, key: str, *, suffix: str | None = None) -> str:
        """Download object to a temp file; caller must delete when done."""
        ext = suffix if suffix is not None else Path(key).suffix
        fd, path = tempfile.mkstemp(suffix=ext or "")
        try:
            with os.fdopen(fd, "wb") as out:
                for chunk in self.iter_stream(key, chunk_size=1024 * 1024):
                    out.write(chunk)
        except Exception:
            try:
                os.remove(path)
            except OSError:
                pass
            raise
        return path

    def is_object_key(self, path_or_key: str | None) -> bool:
        """True when value is a MinIO object key (not a legacy local path)."""
        if not path_or_key:
            return False
        return path_or_key.startswith("documents/") and not os.path.isfile(path_or_key)

    def resolve_local_or_key(self, path_or_key: str) -> str:
        """Return a local filesystem path for processing (materialize if needed)."""
        if self.is_object_key(path_or_key):
            return self.materialize_to_temp(path_or_key)
        if not path_or_key or not os.path.isfile(path_or_key):
            raise FileNotFoundError(f"File not found: {path_or_key}")
        return path_or_key


def _restore_archived(storage: ObjectStorage, key: str) -> bool:
    """The key's document may sit in the HDD archive: bring it back."""
    from services import cache_archive

    return cache_archive.restore_for_key(storage, key)


def _note_read(storage: ObjectStorage, key: str) -> None:
    """A read keeps the document out of the HDD archive (services/cache_archive.py)."""
    from services import cache_archive

    cache_archive.note_read(storage, key)


@lru_cache
def get_object_storage() -> ObjectStorage:
    return ObjectStorage()
