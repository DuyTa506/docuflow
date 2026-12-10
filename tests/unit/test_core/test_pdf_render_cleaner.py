"""Native redaction keeps images/vectors; scan inpaint is best-effort."""

from io import BytesIO

import fitz
import numpy as np
from PIL import Image, ImageDraw

from core.pdf_render.cleaner import (
    inpaint_scan_image,
    redact_native_text,
    translatable_and_reserved,
)
from core.pdf_render.geometry import Rect, Region


def _text_pdf(text="Hello world") -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=300, height=200)
    page.insert_text((40, 80), text, fontsize=14)
    data = doc.tobytes()
    doc.close()
    return data


def _region(role: str, bbox: Rect, *, passthrough: bool = False) -> Region:
    return Region(
        id=f"{role}-{bbox.x0}",
        label=role,
        role=role,
        text="cell" if role == "table" else "body",
        bbox=bbox,
        passthrough=passthrough or role in {"figure", "table", "equation"},
    )


class TestRedactNativeText:
    def test_removes_glyphs_keeps_page(self):
        doc = fitz.open(stream=_text_pdf(), filetype="pdf")
        page = doc[0]
        assert "Hello" in page.get_text()
        n = redact_native_text(page, [Rect(30, 50, 200, 100)], [])
        assert n >= 1
        leftover = page.get_text()
        assert "Hello" not in leftover
        doc.close()

    def test_keeps_embedded_image(self):
        from PIL import Image as PILImage

        img = PILImage.new("RGB", (40, 40), "red")
        buf = BytesIO()
        img.save(buf, format="PNG")
        doc = fitz.open()
        page = doc.new_page(width=300, height=200)
        page.insert_image(fitz.Rect(200, 20, 280, 100), stream=buf.getvalue())
        page.insert_text((40, 80), "Hello world", fontsize=14)
        assert page.get_images()
        redact_native_text(page, [Rect(30, 50, 180, 100)], [])
        assert "Hello" not in page.get_text()
        assert page.get_images()
        doc.close()

    def test_skips_reserved_spans(self):
        doc = fitz.open(stream=_text_pdf("Keep me"), filetype="pdf")
        page = doc[0]
        reserved = [Rect(0, 0, 300, 200)]
        n = redact_native_text(page, [Rect(0, 0, 300, 200)], reserved)
        assert n == 0
        assert "Keep" in page.get_text()
        doc.close()


class TestScanInpaint:
    def test_returns_jpeg_bytes(self):
        img = Image.new("RGB", (200, 100), "white")
        buf = BytesIO()
        img.save(buf, format="JPEG")
        out = inpaint_scan_image(
            buf.getvalue(),
            [Rect(10, 10, 80, 40)],
            [],
            page_w=200,
            page_h=100,
        )
        assert out is not None
        assert out[:2] == b"\xff\xd8"

    def test_a_tall_block_at_the_top_of_the_page_is_cleared(self):
        # The pad grows with the block's height; padding past the top edge gave a
        # negative row index, numpy sliced nothing, and the source text stayed.
        img = Image.new("RGB", (400, 600), "white")
        draw = ImageDraw.Draw(img)
        for y in range(30, 490, 20):
            draw.rectangle((70, y, 330, y + 8), fill="black")
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=95)
        out = inpaint_scan_image(
            buf.getvalue(), [Rect(60, 20, 340, 500)], [], page_w=400, page_h=600
        )
        ink = np.asarray(Image.open(BytesIO(out)).convert("L"))[30:490, 70:330] < 128
        assert ink.mean() < 0.01

    def test_a_page_sized_block_keeps_paper_around_it_to_fill_from(self):
        # A pad of 8% of a page-tall block reached every edge; with no paper left
        # around the mask, inpainting returned the page unchanged.
        img = Image.new("RGB", (400, 600), "white")
        draw = ImageDraw.Draw(img)
        for y in range(30, 570, 20):
            draw.rectangle((40, y, 360, y + 8), fill="black")
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=95)
        out = inpaint_scan_image(
            buf.getvalue(), [Rect(30, 20, 370, 580)], [], page_w=400, page_h=600
        )
        ink = np.asarray(Image.open(BytesIO(out)).convert("L"))[30:570, 40:360] < 128
        assert ink.mean() < 0.01


class TestTranslatableAndReserved:
    def test_tables_reserved_by_default(self):
        body = _region("body", Rect(10, 10, 100, 30))
        table = _region("table", Rect(10, 40, 200, 120), passthrough=True)
        figure = _region("figure", Rect(220, 40, 280, 120), passthrough=True)
        trans, reserved = translatable_and_reserved([body, table, figure])
        assert body.bbox in trans
        assert table.bbox in reserved
        assert figure.bbox in reserved
        assert table.bbox not in trans

    def test_tables_inpainted_when_include_tables(self):
        body = _region("body", Rect(10, 10, 100, 30))
        table = _region("table", Rect(10, 40, 200, 120), passthrough=True)
        figure = _region("figure", Rect(220, 40, 280, 120), passthrough=True)
        trans, reserved = translatable_and_reserved([body, table, figure], include_tables=True)
        assert body.bbox in trans
        assert table.bbox in trans
        assert figure.bbox in reserved
        assert table.bbox not in reserved
        assert figure.bbox not in trans
