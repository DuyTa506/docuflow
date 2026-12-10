"""MinIO object key conventions."""

from __future__ import annotations

import re
from typing import Iterable

from core.pdf_render.geometry import RENDERER_VERSION

# A renderer-versioned export: translations/<tid>.v10.layout.pdf,
# exports/ocr_layout_facsimile_v10.pdf and their .quality.json manifests.
# The tail stays inside one file name, so nothing under translations/<tid>/ matches.
_VERSIONED_EXPORT_RE = re.compile(
    r"^(?P<head>documents/[^/]+/(?:exports|translations)/[^/]+?[._])"
    r"(?P<version>v\d+)(?P<tail>\.[^/]+)$"
)


def document_prefix(doc_id: str) -> str:
    return f"documents/{doc_id}/"


def access_marker_key(doc_id: str) -> str:
    """Empty object whose mtime is the document's last read (services/cache_archive.py)."""
    return f"documents/{doc_id}/last_access"


def original_key(doc_id: str, filename: str) -> str:
    safe = filename.replace(" ", "_")
    return f"documents/{doc_id}/original/{safe}"


def export_key(doc_id: str, name: str) -> str:
    """e.g. name=normalized_auto.docx or digest.docx"""
    return f"documents/{doc_id}/exports/{name}"


def translation_file_key(
    doc_id: str,
    translation_id: str,
    ext: str,
    *,
    pdf_mode: str | None = None,
    renderer_version: str | None = None,
) -> str:
    ext = ext.lstrip(".")
    if ext == "pdf" and pdf_mode:
        version = renderer_version or RENDERER_VERSION
        return f"documents/{doc_id}/translations/{translation_id}.{version}.{pdf_mode}.pdf"
    return f"documents/{doc_id}/translations/{translation_id}.{ext}"


def translation_quality_key(doc_id: str, translation_id: str, pdf_mode: str) -> str:
    return f"documents/{doc_id}/translations/{translation_id}.{RENDERER_VERSION}.{pdf_mode}.quality.json"


def ocr_quality_key(doc_id: str, *, content_type: str, pdf_mode: str) -> str:
    return export_key(doc_id, f"{content_type}_{pdf_mode}_{RENDERER_VERSION}.quality.json")


def versioned_export_parts(key: str) -> tuple[str, str, str] | None:
    """(head, version, tail) of a renderer-versioned export key; None for any other key."""
    m = _VERSIONED_EXPORT_RE.match(key or "")
    return (m.group("head"), m.group("version"), m.group("tail")) if m else None


def other_version_keys(key: str, keys: Iterable[str]) -> list[str]:
    """Those of ``keys`` holding the same export as ``key`` under another renderer version."""
    parts = versioned_export_parts(key)
    if parts is None:
        return []
    head, version, tail = parts
    found = []
    for other in keys:
        o = versioned_export_parts(other)
        if o and o[0] == head and o[2] == tail and o[1] != version:
            found.append(other)
    return found


def stale_export_keys(keys: Iterable[str], *, current: str = RENDERER_VERSION) -> list[str]:
    """Renderer-versioned export keys of any version but ``current``: never read again."""
    return [k for k in keys if (p := versioned_export_parts(k)) and p[1] != current]


def translation_run_prefix(doc_id: str, translation_id: str) -> str:
    """Prefix holding a translation run's offloaded workflow state."""
    return f"documents/{doc_id}/translations/{translation_id}/"


def translation_units_key(doc_id: str, translation_id: str) -> str:
    """Serialized ordered unit list produced by prepare_translation_activity."""
    return f"{translation_run_prefix(doc_id, translation_id)}units.json"


def translation_batch_key(doc_id: str, translation_id: str, fingerprint: str, index: int) -> str:
    """One translated batch's results. `fingerprint` hashes the unit list so a
    re-prepared run with changed source never reuses stale batch outputs —
    an existing key is the checkpoint that lets retries skip finished batches."""
    return f"{translation_run_prefix(doc_id, translation_id)}batches/{fingerprint}/{index:04d}.json"


def ocr_export_name(
    *,
    content_type: str,
    mode: str,
    fmt: str,
    pdf_mode: str | None = None,
) -> str:
    """Build export object basename for OCR/normalized downloads."""
    if fmt == "pdf" and pdf_mode:
        return f"{content_type}_{mode}_{pdf_mode}_{RENDERER_VERSION}.{fmt}"
    return f"{content_type}_{mode}.{fmt}"


def page_image_key(doc_id: str, page_number: int) -> str:
    return f"documents/{doc_id}/pages/{page_number:04d}.jpg"


def export_bg_prefix(doc_id: str) -> str:
    """All export-DPI page background JPEGs for a document."""
    return f"documents/{doc_id}/export_bg/"


def export_bg_key(
    doc_id: str,
    page_number: int,
    *,
    dpi: int,
    max_size: int,
    quality: int,
) -> str:
    """Higher-DPI page background used by layout/facsimile PDF export.

    Distinct from ``page_image_key`` (OCR-capped ~1344px). Params in the path
    so changing DPI/quality does not reuse stale blobs.
    """
    return (
        f"documents/{doc_id}/export_bg/"
        f"d{int(dpi)}_m{int(max_size)}_q{int(quality)}/"
        f"p{int(page_number):04d}.jpg"
    )


def layout_crop_key(doc_id: str, page_number: int, seq: int) -> str:
    return f"documents/{doc_id}/crops/{page_number:04d}_{seq:04d}.jpg"


def normalized_content_key(doc_id: str) -> str:
    return f"documents/{doc_id}/content/normalized.md"


def ocr_content_key(doc_id: str) -> str:
    return f"documents/{doc_id}/content/ocr.md"


def summary_export_key(doc_id: str, summary_id: str, fmt: str = "docx") -> str:
    return export_key(doc_id, f"summary_{summary_id}.{fmt}")


def tree_data_key(doc_id: str, tree_index_id: str) -> str:
    return f"documents/{doc_id}/tree/{tree_index_id}.json"
