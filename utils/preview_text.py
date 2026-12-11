"""Preview / truncation helpers for large document text."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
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


def page_breaks(text: str) -> list[tuple[int, int]]:
    """(start, end) of every page-break rule in ``text``."""
    return [m.span() for m in _PAGE_BREAK.finditer(text)]


def preview_flat_text(
    text: str,
    preview_pages: int | None,
    *,
    chars_per_page: int = 3000,
    page_from: int = 1,
    breaks: Sequence[tuple[int, int]] | None = None,
) -> tuple[str, bool]:
    """``breaks``: ``page_breaks(text)`` computed earlier, to skip the scan."""
    if not text:
        return "", False
    if preview_pages is None or preview_pages <= 0:
        return text, False
    last = page_from + preview_pages - 1
    if breaks is None:
        breaks = page_breaks(text)
    if breaks:
        total = len(breaks) + 1
        if page_from == 1 and last >= total:
            return text, False
        if page_from > total:
            return "", True
        start = breaks[page_from - 2][1] if page_from > 1 else 0
        end = breaks[last - 1][0] if last < total else len(text)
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


@dataclass(frozen=True)
class PreviewSource:
    """A text parsed once so any page window can be cut from it cheaply.

    Exactly one shape is set: ``elements`` (translated layout blocks reduced to
    page number + stripped text), ``breaks`` (flat text and its page-break
    offsets), or neither (``text`` is served whole, never cut).
    """

    text: str | None = None
    breaks: tuple[tuple[int, int], ...] | None = None
    elements: tuple[dict, ...] | None = None
    max_page: int | None = None
    nbytes: int = 0

    @classmethod
    def from_elements(cls, elements: Iterable[dict]) -> PreviewSource:
        slim = tuple(
            {
                "page_number": e.get("page_number"),
                "text_content": (e.get("text_content") or e.get("text") or "").strip(),
            }
            for e in elements
        )
        size = sys.getsizeof(slim) + sum(
            sys.getsizeof(e) + sys.getsizeof(e["text_content"]) for e in slim
        )
        max_page = max((e["page_number"] or 1) for e in slim) if slim else None
        return cls(elements=slim, max_page=max_page, nbytes=size)

    @classmethod
    def from_text(cls, text: str | None) -> PreviewSource:
        if not text:
            return cls.whole(text)
        breaks = tuple(page_breaks(text))
        size = sys.getsizeof(text) + sys.getsizeof(breaks) + 64 * len(breaks)
        return cls(text=text, breaks=breaks, nbytes=size)

    @classmethod
    def whole(cls, text: str | None) -> PreviewSource:
        return cls(text=text, nbytes=sys.getsizeof(text))

    def window(self, preview_pages: int | None, page_from: int = 1) -> tuple[str | None, bool]:
        """The same (content, truncated) the uncached helper gives for the raw payload."""
        if self.elements is not None:
            return preview_translated_elements(self.elements, preview_pages, page_from=page_from)
        if self.breaks is not None:
            return preview_flat_text(
                self.text, preview_pages, page_from=page_from, breaks=self.breaks
            )
        return self.text, False
