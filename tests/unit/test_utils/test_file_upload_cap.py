"""Override uploads (text, translation, summary) are read with a size cap.

`extract_text_from_upload` read the whole file into memory with one unbounded
`await file.read()`. A correction file is a few hundred KB; anything past
MAX_OVERRIDE_UPLOAD_BYTES (default 20 MiB) is refused with 413.
"""

import asyncio
from io import BytesIO

import pytest
from fastapi import HTTPException, UploadFile

from config.settings import settings
from utils.file_upload import extract_text_from_upload


def _upload(data: bytes, name: str = "fix.txt") -> UploadFile:
    return UploadFile(file=BytesIO(data), filename=name)


def test_default_cap_is_20_mib():
    assert settings.max_override_upload_bytes == 20 * 1024 * 1024


def test_under_the_cap_is_read(monkeypatch):
    monkeypatch.setattr(settings, "max_override_upload_bytes", 1000)
    assert asyncio.run(extract_text_from_upload(_upload(b"x" * 1000))) == "x" * 1000


def test_over_the_cap_is_413(monkeypatch):
    monkeypatch.setattr(settings, "max_override_upload_bytes", 1000)
    with pytest.raises(HTTPException) as exc:
        asyncio.run(extract_text_from_upload(_upload(b"x" * 1001)))
    assert exc.value.status_code == 413
    assert "1000" in exc.value.detail


def test_reads_in_chunks_not_all_at_once(monkeypatch):
    """A 1 GB upload must not be pulled into memory just to be refused."""
    monkeypatch.setattr(settings, "max_override_upload_bytes", 10)
    upload = _upload(b"x" * 10_000_000)
    sizes = []
    real_read = upload.read

    async def spy(size=-1):
        sizes.append(size)
        return await real_read(size)

    upload.read = spy
    with pytest.raises(HTTPException):
        asyncio.run(extract_text_from_upload(upload))
    assert sizes and all(0 < s <= 1024 * 1024 for s in sizes)


def test_empty_file_is_still_400():
    with pytest.raises(HTTPException) as exc:
        asyncio.run(extract_text_from_upload(_upload(b"")))
    assert exc.value.status_code == 400
