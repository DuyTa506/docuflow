"""Page classification parses only what it reads: the text lines.

`classify_pages` used docling-parse's default content config, which builds
pydantic objects for every char cell, word cell, shape and embedded bitmap of
every page — only to join the text lines. That was ~45 s of a 516-page book
(DOC_008) before the first page could be extracted. The text lines need the
char cells computed in C++, nothing else materialised.
"""

from unittest.mock import MagicMock

import pytest

from services.extractors.docling_pdf_extractor import classify_pages


class _RecordingDoc:
    def __init__(self):
        self.kwargs = None

    def iterate_pages(self, **kwargs):
        self.kwargs = kwargs
        page = MagicMock()
        page.textline_cells = []
        yield 1, page


def test_classification_parses_only_text_lines():
    from docling_parse.pdf_parser import ContentLevel

    doc = _RecordingDoc()
    classify_pages(doc, threshold=50)

    cfg = doc.kwargs.get("content_config")
    assert cfg is not None, "default config materialises chars, words, shapes, bitmaps"
    assert cfg.line_cells_content_level == ContentLevel.COMPUTE_AND_MATERIALIZE
    # Lines are built from chars in C++; the chars themselves stay there.
    assert cfg.char_cells_content_level == ContentLevel.COMPUTE
    assert cfg.word_cells_content_level == ContentLevel.SKIP
    assert cfg.shapes_content_level == ContentLevel.SKIP
    assert cfg.bitmaps_content_level == ContentLevel.SKIP


def test_lean_parse_classifies_a_real_pdf_like_the_full_parse(tmp_path):
    """The text lines — hence the classification — must not change."""
    pymupdf = pytest.importorskip("pymupdf")
    from docling_parse.pdf_parser import DoclingPdfParser

    path = tmp_path / "mixed.pdf"
    pdf = pymupdf.open()
    text_page = pdf.new_page()
    text_page.insert_text(
        (72, 72), "Semi-supervised classification with graph convolutional networks. " * 3
    )
    text_page.draw_rect(pymupdf.Rect(72, 200, 300, 260), color=(0, 0, 0))
    pdf.new_page()  # blank
    image_page = pdf.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 64, 64), False)
    pix.clear_with(200)
    image_page.insert_image(pymupdf.Rect(72, 72, 400, 400), pixmap=pix)
    pdf.save(path)

    full = DoclingPdfParser().load(str(path))
    expected = {}
    for page_no, page in full.iterate_pages():
        from services.extractors.text_layer_quality import classify_extracted_text

        expected[page_no] = classify_extracted_text(
            "".join(c.text or "" for c in page.textline_cells), min_chars=50
        )

    lean = DoclingPdfParser().load(str(path))
    assert classify_pages(lean, threshold=50) == expected
    assert expected == {1: "text", 2: "scanned", 3: "scanned"}
