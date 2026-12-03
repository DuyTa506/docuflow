"""Saving a rendered PDF must never return a file that cannot be read back.

Real run, 2026-12-03: the OCR PDF of a 478-page book failed with
"code=4: source object number out of range". The source PDF was sound and the
in-memory output was sound; MuPDF 1.27's ``garbage=4`` (object dedup) wrote
page 213's /Resources pointing at objects it had just dropped. ``garbage=3``
saved the same document correctly. Dedup stays the first choice because it
is what keeps page-by-page exports from growing several-fold.
"""

import re

import fitz

from core.pdf_render.renderer import _save_pdf_bytes


def _good_pdf() -> bytes:
    doc = fitz.open()
    doc.new_page().insert_text((50, 50), "hello")
    return doc.tobytes()


def _dangling_pdf() -> bytes:
    """Same file, but the page's /Resources points at an object that is not there."""
    good = _good_pdf()
    ref = re.search(rb"/Resources (\d+) 0 R", good).group(0)
    return good.replace(ref, b"/Resources 9999 0 R")


class _Doc:
    """Stands in for a fitz.Document whose dedup save is broken."""

    def __init__(self, broken_at_garbage: int):
        self.broken_at_garbage = broken_at_garbage
        self.calls = []

    def tobytes(self, **kwargs):
        self.calls.append(kwargs["garbage"])
        if kwargs["garbage"] == self.broken_at_garbage:
            return _dangling_pdf()
        return _good_pdf()


def _readable(data: bytes) -> bool:
    try:
        fitz.open().insert_pdf(fitz.open(stream=data, filetype="pdf"))
        return True
    except RuntimeError:
        return False


def test_dedup_save_is_used_when_it_is_sound():
    doc = _Doc(broken_at_garbage=-1)

    data = _save_pdf_bytes(doc)

    assert doc.calls == [4]
    assert _readable(data)


def test_broken_dedup_save_falls_back_to_plain_garbage_collection():
    doc = _Doc(broken_at_garbage=4)

    data = _save_pdf_bytes(doc)

    assert doc.calls == [4, 3]
    assert _readable(data)
