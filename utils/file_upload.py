"""
Utility for extracting plain text from user-uploaded correction files.

Supported formats:
  .txt  — read as UTF-8 text
  .docx — extract paragraph text via python-docx

Used by translation, summary, and OCR-text upload/override endpoints.
"""

from fastapi import HTTPException, UploadFile

from config.settings import settings

ALLOWED_EXTENSIONS = {".txt", ".docx"}
_READ_CHUNK = 1024 * 1024


async def extract_text_from_upload(file: UploadFile) -> str:
    """
    Read an uploaded .txt or .docx file and return its plain text content.

    Args:
        file: FastAPI UploadFile from a multipart/form-data request.

    Returns:
        Extracted text string (stripped of leading/trailing whitespace).

    Raises:
        HTTPException 400: if the file type is unsupported or content is empty.
        HTTPException 413: if the file is larger than MAX_OVERRIDE_UPLOAD_BYTES.
    """
    filename = file.filename or ""
    ext = _get_extension(filename)

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: .txt, .docx",
        )

    raw_bytes = await _read_capped(file, settings.max_override_upload_bytes)
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if ext == ".txt":
        text = _read_txt(raw_bytes)
    else:
        text = _read_docx(raw_bytes)

    text = text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="No text content found in uploaded file.")

    return text


# ── Private helpers ──────────────────────────────────────────────────


async def _read_capped(file: UploadFile, limit: int) -> bytes:
    """Read in chunks and stop as soon as the file passes ``limit`` bytes."""
    chunks, total = [], 0
    while chunk := await file.read(_READ_CHUNK):
        total += len(chunk)
        if total > limit:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file is larger than the {limit} byte limit for correction files.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _get_extension(filename: str) -> str:
    import os

    return os.path.splitext(filename.lower())[1]


def _read_txt(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="replace")


def _read_docx(data: bytes) -> str:
    try:
        from io import BytesIO

        import docx

        doc = docx.Document(BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)
    except ImportError:
        raise HTTPException(
            status_code=500,
            detail="python-docx is not installed. Cannot read .docx files.",
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to parse .docx file: {exc}",
        )
