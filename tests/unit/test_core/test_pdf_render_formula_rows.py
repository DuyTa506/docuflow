"""A scanned "label: formula" row keeps the formula's own pixels.

Power Topologies Handbook p.86 lists formulas as rows ("FET on, increasing
current:   t₁ = 1/f_switch · …"), OCR'd as one text element per row. Redrawing
the whole row as text turned typeset fractions into a line of Unicode; only the
label needs translating. The row is split at the wide blank gap between label
and formula: the label is masked and redrawn, the formula is kept as an image.
"""

from io import BytesIO

import numpy as np
from PIL import Image

from core.pdf_render.formula_rows import split_formula_rows
from core.pdf_render.geometry import Rect, Region

ROW = "FET dẫn, dòng điện tăng:  \\( t_{1} = \\frac{1}{f_{switch}} \\)"


def _page(ink_spans, *, w=850, h=1100, y0=260, y1=282):
    """A white page whose row at y0..y1 has ink in the given x spans (page units)."""
    arr = np.full((h * 2, w * 2), 255, dtype=np.uint8)  # image at 2× the page size
    for x0, x1 in ink_spans:
        for x in range(x0 * 2, x1 * 2, 6):  # glyph-like strokes with small gaps
            arr[y0 * 2 + 4 : y1 * 2 - 4, x : x + 4] = 0
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _row(text=ROW):
    return Region(id="r1", label="text", role="body", text=text, bbox=Rect(160, 260, 520, 282))


def test_row_splits_into_label_and_kept_formula():
    image = _page([(162, 330), (395, 518)])  # label ink, 65-unit gap, formula ink

    label, formula = split_formula_rows([_row()], image, page_w=850, page_h=1100)

    assert label.text == "FET dẫn, dòng điện tăng:"
    assert label.role == "body" and not label.passthrough
    assert formula.role == "equation" and formula.passthrough
    assert 330 <= label.bbox.x1 <= 395 <= formula.bbox.x0 + 3
    assert formula.bbox.x1 == 520


def test_no_clear_gap_leaves_the_row_as_text():
    image = _page([(162, 518)])

    assert split_formula_rows([_row()], image, page_w=850, page_h=1100) == [_row()]


def test_prose_and_missing_image_are_untouched():
    prose = _row("Plain sentence with no formula at the end.")
    image = _page([(162, 330), (395, 518)])

    assert split_formula_rows([prose], image, page_w=850, page_h=1100) == [prose]
    assert split_formula_rows([_row()], None, page_w=850, page_h=1100) == [_row()]
