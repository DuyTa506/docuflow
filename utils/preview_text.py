"""Preview / truncation helpers for large document text."""

from __future__ import annotations

import re
from itertools import groupby
from typing import Any, Iterable, Sequence

PAGE_SEPARATOR = "\n\n---\n\n"
# Page text is joined with a markdown rule (see utils/text_assembly.py).
_PAGE_BREAK = re.compile(r"\n[ \t]*---[ \t]*\n")


def preview_from_page_markdown(
    pages: Sequence[Any],
    preview_pages: int | None,
    *,
    field: str = "markdown_content",
    separator: str = "\n\n---\n\n",
) -> tuple[str, bool, int]:
    total = len(pages)
    if not pages:
        return "", False, 0
    if preview_pages is None or preview_pages <= 0 or preview_pages >= total:
        content = separator.join((getattr(p, field) or "") for p in pages)
        return content, False, total
    selected = pages[:preview_pages]
    content = separator.join((getattr(p, field) or "") for p in selected)
    return content, True, total


def page_range(
    page_from: int, preview_pages: int | None, total_pages: int | None
) -> tuple[int, int | None]:
    """Pages a response covers: (first, last); last is None when the window is past the end."""
    if not preview_pages:
        return 1, total_pages
    last = page_from + preview_pages - 1
    if total_pages:
        if page_from > total_pages:
            return page_from, None
        last = min(last, total_pages)
    return page_from, last


def preview_flat_text(
    text: str,
    preview_pages: int | None,
    *,
    chars_per_page: int = 3000,
    page_from: int = 1,
) -> tuple[str, bool]:
    if not text:
        return "", False
    if preview_pages is None or preview_pages <= 0:
        return text, False
    last = page_from + preview_pages - 1
    breaks = list(_PAGE_BREAK.finditer(text))
    if breaks:
        total = len(breaks) + 1
        if page_from == 1 and last >= total:
            return text, False
        if page_from > total:
            return "", True
        start = breaks[page_from - 2].end() if page_from > 1 else 0
        end = breaks[last - 1].start() if last < total else len(text)
        window = text[start:end]
        return (window.strip() if page_from > 1 else window.rstrip()), True
    start = (page_from - 1) * chars_per_page
    limit = last * chars_per_page
    if start == 0 and len(text) <= limit:
        return text, False
    if start >= len(text):
        return "", True
    window = text[start:limit]
    return (window + "\n\n…" if len(text) > limit else window), True


def preview_translated_elements(
    elements: Iterable[dict],
    preview_pages: int | None,
    *,
    page_from: int = 1,
) -> tuple[str, bool]:
    elems = list(elements)
    if not elems:
        return "", False
    if preview_pages is None or preview_pages <= 0:
        return _flatten_elements(elems), False
    max_page = max((e.get("page_number") or 1) for e in elems)
    last = page_from + preview_pages - 1
    if page_from == 1 and last >= max_page:
        return _flatten_elements(elems), False
    filtered = [e for e in elems if page_from <= (e.get("page_number") or 1) <= last]
    return _flatten_elements(filtered), True


def _flatten_elements(elements: list[dict]) -> str:
    pages = []
    for _, page in groupby(elements, key=lambda e: e.get("page_number") or 1):
        parts = [
            t.strip() for e in page if (t := e.get("text_content") or e.get("text") or "").strip()
        ]
        if parts:
            pages.append("\n\n".join(parts))
    return PAGE_SEPARATOR.join(pages)
