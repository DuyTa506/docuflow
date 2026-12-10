"""End-to-end hybrid renderer: layout, facsimile, two-column."""

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import fitz
import numpy as np
from PIL import Image, ImageDraw

from core.pdf_render.renderer import render_document_pdf


def _page(w=300, h=200, page_type="text"):
    return SimpleNamespace(
        page_number=1,
        image_width=w,
        image_height=h,
        image_key=None,
        page_type=page_type,
    )


def _source_pdf(text="Hello world") -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=300, height=200)
    page.insert_text((40, 80), text, fontsize=14)
    data = doc.tobytes()
    doc.close()
    return data


def _scan_jpeg_with_text(w=400, h=300, text="SOURCE TABLE TEXT", box=(40, 80, 360, 200)) -> bytes:
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle(box, outline=(80, 80, 80), width=2)
    draw.text((box[0] + 8, box[1] + 8), text, fill=(0, 0, 0))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


class TestLayoutRender:
    def test_replaces_source_text(self):
        src = _source_pdf("Hello world")
        elements = [
            {
                "page_number": 1,
                "label": "text",
                "text_content": "Xin chao the gioi",
                "bbox": {"x1": 30, "y1": 50, "x2": 250, "y2": 100},
            }
        ]
        result = render_document_pdf(
            pages=[_page()],
            elements=elements,
            original_pdf_bytes=src,
            pdf_mode="layout",
            text_kind="translation",
            lang="vi",
        )
        assert result.pdf_bytes[:4] == b"%PDF"
        doc = fitz.open(stream=result.pdf_bytes, filetype="pdf")
        try:
            text = doc[0].get_text().replace("\xa0", " ")
            assert "Xin chao" in text
            assert "Hello world" not in text
        finally:
            doc.close()

    def test_two_column_regions_stay_apart(self):
        doc = fitz.open()
        page = doc.new_page(width=595, height=400)
        page.insert_text((40, 80), "Left original", fontsize=11)
        page.insert_text((320, 80), "Right original", fontsize=11)
        src = doc.tobytes()
        doc.close()
        elements = [
            {
                "page_number": 1,
                "label": "text",
                "text_content": "Cot trai da dich",
                "bbox": {"x1": 40, "y1": 60, "x2": 250, "y2": 120},
            },
            {
                "page_number": 1,
                "label": "text",
                "text_content": "Cot phai da dich",
                "bbox": {"x1": 320, "y1": 60, "x2": 540, "y2": 120},
            },
        ]
        result = render_document_pdf(
            pages=[_page(595, 400)],
            elements=elements,
            original_pdf_bytes=src,
            pdf_mode="layout",
            text_kind="translation",
            lang="vi",
        )
        out = fitz.open(stream=result.pdf_bytes, filetype="pdf")
        try:
            text = out[0].get_text().replace("\xa0", " ")
            assert "Cot trai" in text
            assert "Cot phai" in text
            overlaps = [
                i for i in result.quality.issues if i.kind in {"column_overlap", "block_overlap"}
            ]
            assert not overlaps
        finally:
            out.close()


class TestScanTableTranslation:
    def test_translation_redraws_table_without_source_crop(self):
        """Scan translation must not paste the OCR table crop over inpainted cells."""
        import base64

        page_jpeg = _scan_jpeg_with_text()
        crop = _scan_jpeg_with_text(w=320, h=120, text="SOURCE TABLE TEXT", box=(4, 4, 316, 116))
        html = (
            "<table><tr><td>Flag</td><td>Translated cell</td></tr>"
            "<tr><td>--no-mmap</td><td>Load into RAM</td></tr></table>"
        )
        elements = [
            {
                "page_number": 1,
                "label": "table",
                "text_content": html,
                "bbox": {"x1": 40, "y1": 80, "x2": 360, "y2": 200},
                "crop_image_base64": base64.b64encode(crop).decode(),
            }
        ]
        result = render_document_pdf(
            pages=[_page(400, 300, page_type="scanned")],
            elements=elements,
            pdf_mode="layout",
            text_kind="translation",
            lang="en",
            page_backgrounds={1: page_jpeg},
        )
        doc = fitz.open(stream=result.pdf_bytes, filetype="pdf")
        try:
            text = doc[0].get_text().replace("\xa0", " ")
            assert "Translated cell" in text or "Load into RAM" in text
            assert "SOURCE TABLE TEXT" not in text
        finally:
            doc.close()

    def test_translation_skips_table_crop_insert(self):
        import base64

        page_jpeg = _scan_jpeg_with_text()
        crop = _scan_jpeg_with_text(w=320, h=120, text="CROP SOURCE", box=(4, 4, 316, 116))
        html = "<table><tr><td>A</td><td>B</td></tr></table>"
        elements = [
            {
                "page_number": 1,
                "label": "table",
                "text_content": html,
                "bbox": {"x1": 40, "y1": 80, "x2": 360, "y2": 200},
                "crop_image_base64": base64.b64encode(crop).decode(),
            }
        ]
        with patch("core.pdf_render.renderer._insert_image") as mock_insert:
            render_document_pdf(
                pages=[_page(400, 300, page_type="scanned")],
                elements=elements,
                pdf_mode="layout",
                text_kind="translation",
                lang="en",
                page_backgrounds={1: page_jpeg},
            )
            # Page background uses insert_image on the fitz page directly;
            # table crop path goes through _insert_image helper — must not fire.
            assert mock_insert.call_count == 0


class TestFacsimileRender:
    def test_invisible_text_is_searchable(self):
        elements = [
            {
                "page_number": 1,
                "label": "text",
                "text_content": "Searchable OCR line",
                "bbox": {"x1": 40, "y1": 40, "x2": 260, "y2": 70},
            }
        ]
        result = render_document_pdf(
            pages=[_page(page_type="scanned")],
            elements=elements,
            pdf_mode="facsimile",
            text_kind="ocr",
        )
        doc = fitz.open(stream=result.pdf_bytes, filetype="pdf")
        try:
            assert "Searchable OCR" in doc[0].get_text().replace("\xa0", " ")
        finally:
            doc.close()


class TestInlineMathInLayoutPdf:
    def test_no_raw_dollar_latex_in_output(self):
        elements = [
            {
                "page_number": 1,
                "label": "text",
                "text_content": "Chu kỳ lấy mẫu $T_{sample} = T_S / N$ giây",
                "bbox": {"x1": 30, "y1": 50, "x2": 280, "y2": 120},
            }
        ]
        result = render_document_pdf(
            pages=[_page()],
            elements=elements,
            original_pdf_bytes=_source_pdf("Sampling period"),
            pdf_mode="layout",
            text_kind="translation",
            lang="vi",
        )
        doc = fitz.open(stream=result.pdf_bytes, filetype="pdf")
        try:
            text = doc[0].get_text().replace("\xa0", " ")
            assert "$" not in text and "{" not in text
            assert "T_sample" in text
        finally:
            doc.close()


class TestOverflowKeepsPageCount:
    """Live regression (E2E): every exported PDF had more pages than its source
    (Digital Control 159 → 170 OCR / 178 translated), so page N of the export
    no longer matched page N of the book. Overflow now goes into a note on the
    same page instead of an appended continuation page."""

    def _render(self, mode):
        elements = [
            {
                "page_number": 1,
                "label": "text",
                "text_content": "Đoạn văn rất dài cần tràn khung. " * 200,
                "bbox": {"x1": 30, "y1": 50, "x2": 120, "y2": 70},
            }
        ]
        return render_document_pdf(
            pages=[_page()],
            elements=elements,
            original_pdf_bytes=_source_pdf("Short"),
            pdf_mode=mode,
            text_kind="translation",
            lang="vi",
        )

    def test_layout_overflow_does_not_add_pages(self):
        """The text that does not fit used to go into a hidden PDF note (33k
        characters of one book). The page now grows at the bottom and prints it."""
        result = self._render("layout")
        doc = fitz.open(stream=result.pdf_bytes, filetype="pdf")
        try:
            assert doc.page_count == 1
            assert not list(doc[0].annots())
            assert doc[0].rect.height > 200
            text = " ".join(doc[0].get_text().split())
            assert text.count("tràn khung") >= 195  # all 200 sentences are on the page
        finally:
            doc.close()
        assert result.continuation_pages == 0
        assert any(i["kind"] == "overflow" for i in result.quality.to_dict()["issues"])

    def test_facsimile_overflow_does_not_add_pages(self):
        result = self._render("facsimile")
        doc = fitz.open(stream=result.pdf_bytes, filetype="pdf")
        try:
            assert doc.page_count == 1
        finally:
            doc.close()


def test_labels_of_one_formula_list_share_one_font_size():
    """Power Topologies Handbook p.112: each label beside its equation was fitted on
    its own into a box as wide as the English label, so one row came out at 12 pt
    and the next at 7 pt. Labels reach to their equation and share one size."""
    from core.pdf_render.fonts import fitz_font, resolve_render_font_path
    from core.pdf_render.geometry import PageMeta
    from core.pdf_render.regions import build_page_scene
    from core.pdf_render.renderer import _layout_page_text

    labels = [
        "Các FET đang ở trạng thái dẫn (on), dòng điện tăng dần:",
        "Thời gian khử từ:",
        "Các FET ở trạng thái ngắt, không có dòng điện (nếu t₂ > td):",
    ]
    elements = []
    for i, label in enumerate(labels):
        y = 260 + 45 * i
        bbox = {"x1": 160, "y1": y, "x2": 330, "y2": y + 20}
        elements.append(
            {
                "label": "text",
                "text_content": label,
                "sequence_order": 2 * i,
                "bbox": bbox,
                "page_number": 1,
            }
        )
        elements.append(
            {
                "label": "equation",
                "text_content": "\\[ t_{1}=t_{2} \\]",
                "sequence_order": 2 * i + 1,
                "page_number": 1,
                "bbox": {"x1": 394, "y1": y - 4, "x2": 560, "y2": y + 28},
            }
        )
    meta = PageMeta(page_number=1, width=850, height=1100, image_width=850, image_height=1100)
    scene = build_page_scene(elements, meta, source_hint="ocr")
    page = fitz.open().new_page(width=850, height=1100)

    drawn, _, _ = _layout_page_text(
        page, scene, fitz_font("vi"), resolve_render_font_path("vi"), visible=True, lang="vi"
    )

    sizes = {round(fitted.fontsize, 1) for region, _, fitted in drawn if region.role == "body"}
    assert len(sizes) == 1
    # A long label may take two lines within its equation's row height.
    assert sizes.pop() >= 9.0
    rects = [rect for region, rect, _ in drawn if region.role == "body"]
    assert all(380 <= r.x1 < 394 for r in rects)


def _red_jpeg(w=90, h=90) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (w, h), (220, 20, 20)).save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _figure_on_native_page(**figure_keys):
    """A text-layer page with a figure: the page is copied, the crop is never needed."""
    elements = [
        {
            "page_number": 1,
            "sequence_order": 0,
            "label": "image",
            "text_content": "",
            "bbox": {"x1": 150, "y1": 100, "x2": 240, "y2": 190},
            **figure_keys,
        },
        {
            "page_number": 1,
            "sequence_order": 1,
            "label": "text",
            "text_content": "Xin chao",
            "bbox": {"x1": 30, "y1": 50, "x2": 250, "y2": 100},
        },
    ]
    storage = SimpleNamespace(get_bytes=lambda key: _red_jpeg())
    with patch("services.object_storage.get_object_storage", return_value=storage):
        result = render_document_pdf(
            pages=[_page()],
            elements=elements,
            original_pdf_bytes=_source_pdf("Hello world"),
            pdf_mode="layout",
            text_kind="translation",
            lang="vi",
        )
    doc = fitz.open(stream=result.pdf_bytes, filetype="pdf")
    try:
        pix = doc[0].get_pixmap(clip=fitz.Rect(160, 110, 230, 180))
        r, g, b = pix.pixel(35, 35)[:3]
        return r > 180 and g < 80 and b < 80
    finally:
        doc.close()


def test_a_translated_figure_replaces_the_one_on_a_copied_page():
    """SMPSRM p54: the block diagram's labels were translated into a new crop, but
    the copied text-layer page kept its own English figure."""
    assert _figure_on_native_page(
        crop_image_key="crops/0054_0001.vi.jpg", source_crop_image_key="crops/0054_0001.jpg"
    )


def test_an_untranslated_figure_is_not_pasted_over_the_copied_one():
    assert not _figure_on_native_page(crop_image_key="crops/0054_0001.jpg")


def _scan_with_hidden_text_layer() -> bytes:
    """A searchable scan: the visible ink is a page-sized image, the text layer is hidden."""
    img = Image.new("RGB", (300, 200), "white")
    ImageDraw.Draw(img).rectangle((40, 130, 260, 170), fill="black")
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=95)
    doc = fitz.open()
    page = doc.new_page(width=300, height=200)
    page.insert_image(page.rect, stream=buf.getvalue())
    page.insert_text((40, 160), "Hello world", fontsize=14, render_mode=3)
    data = doc.tobytes()
    doc.close()
    return data


def test_the_ink_of_a_searchable_scan_is_cleared_under_the_translation():
    elements = [
        {
            "page_number": 1,
            "label": "text",
            "text_content": "Xin chao",
            "bbox": {"x1": 30, "y1": 40, "x2": 270, "y2": 180},
        }
    ]
    result = render_document_pdf(
        pages=[_page()],
        elements=elements,
        original_pdf_bytes=_scan_with_hidden_text_layer(),
        pdf_mode="layout",
        text_kind="translation",
        lang="vi",
    )
    doc = fitz.open(stream=result.pdf_bytes, filetype="pdf")
    try:
        pix = doc[0].get_pixmap(dpi=72, colorspace=fitz.csGRAY)
    finally:
        doc.close()
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w)
    # The short translation sits at the top of the block; the source bar below it must be gone.
    assert (gray[140:165, 50:250] < 128).mean() < 0.05


def test_math_in_a_translated_table_cell_reads_as_symbols():
    # SMPC p.55: "Di/dt bật tối đa 500A/ \( \mu \) s" printed the TeX inside the table.
    elements = [
        {
            "page_number": 1,
            "label": "table",
            "text_content": "<table><tr><td>di/dt</td><td>500A/ \\( \\mu \\) s</td></tr></table>",
            "bbox": {"x1": 20, "y1": 20, "x2": 280, "y2": 120},
        }
    ]
    result = render_document_pdf(
        pages=[_page()],
        elements=elements,
        original_pdf_bytes=_source_pdf("table"),
        pdf_mode="layout",
        text_kind="translation",
        lang="vi",
    )
    doc = fitz.open(stream=result.pdf_bytes, filetype="pdf")
    try:
        text = doc[0].get_text()
    finally:
        doc.close()
    assert "µ" in text  # micro sign, as \\mu maps for units like µs
    assert "\\(" not in text and "\\mu" not in text


def _source_with_drawing(y_line=None) -> bytes:
    doc = fitz.open()
    page = doc.new_page(width=300, height=200)
    page.insert_text((30, 60), "Short source paragraph.", fontsize=10)
    if y_line is not None:  # artwork no layout region covers (an axis label, a rule)
        page.draw_rect(
            fitz.Rect(20, y_line, 280, y_line + 30), color=(0, 0, 0), fill=(0.2, 0.2, 0.2)
        )
    data = doc.tobytes()
    doc.close()
    return data


def _render_one(text, box, source):
    return render_document_pdf(
        pages=[_page()],
        elements=[{"page_number": 1, "label": "text", "text_content": text, "bbox": box}],
        original_pdf_bytes=source,
        pdf_mode="layout",
        text_kind="translation",
        lang="vi",
    )


def _spans(pdf_bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        return [
            s
            for b in doc[0].get_text("dict")["blocks"]
            for line in b.get("lines", [])
            for s in line["spans"]
            if s["text"].strip()
        ]
    finally:
        doc.close()


class TestLongerTranslationLayout:
    """A translation runs ~1.3× the source. The fitter shrank it to 7 pt before it
    tried the blank paper below (31% of one book's text at 7 pt), and the growth
    only avoided layout regions, so it ran into artwork the layout missed."""

    TEXT = "Bản dịch dài hơn bản gốc nên cần thêm chỗ. " * 6
    BOX = {"x1": 30, "y1": 50, "x2": 270, "y2": 70}

    def test_text_grows_into_blank_paper_before_it_shrinks(self):
        result = _render_one(self.TEXT, self.BOX, _source_with_drawing())

        sizes = [s["size"] for s in _spans(result.pdf_bytes)]
        assert sizes and min(sizes) >= 9.5

    def test_growth_stops_at_artwork_no_region_covers(self):
        result = _render_one(self.TEXT, self.BOX, _source_with_drawing(y_line=110))

        doc = fitz.open(stream=result.pdf_bytes, filetype="pdf")
        try:
            page_h = 200
            for s in _spans(result.pdf_bytes):
                if s["bbox"][1] < page_h:  # on the page proper, not the added strip
                    assert s["bbox"][3] <= 110.5, s
        finally:
            doc.close()


def _cover_scan(w=400, h=300, bg=(10, 20, 60), ink=(250, 250, 250)) -> bytes:
    """A dark cover: a photo-like gradient with a big light title in a box."""
    arr = np.zeros((h, w, 3), dtype=np.uint8)
    arr[:] = bg
    arr[:, :, 2] = np.clip(np.linspace(40, 120, w)[None, :], 0, 255).astype(np.uint8)
    arr[::3, :, :] += 25  # photo texture: fine light streaks
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    for x in range(44, 340, 30):  # two lines of 32 px glyphs
        draw.rectangle((x, 64, x + 12, 96), fill=ink)
        draw.rectangle((x, 108, x + 12, 140), fill=ink)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _render_cover(text, label="title"):
    return render_document_pdf(
        pages=[_page(400, 300, page_type="scanned")],
        elements=[
            {
                "page_number": 1,
                "label": label,
                "text_content": text,
                "bbox": {"x1": 40, "y1": 60, "x2": 360, "y2": 145},
            }
        ],
        pdf_mode="layout",
        text_kind="translation",
        lang="vi",
        page_backgrounds={1: _cover_scan()},
    )


class TestCoverStyle:
    """Covers came out with the title in 12 pt black on a dark photo ("Bộ nguồn xung"
    where "Switch-Mode Power Supply" stood in 36 pt white), "**SỰ THAY ĐỔI**" with
    its markdown, and a blurred block where the source title had been."""

    def test_the_translation_keeps_the_source_colour_and_size(self):
        spans = _spans(_render_cover("Bộ nguồn xung").pdf_bytes)

        assert spans
        colour = spans[0]["color"]
        r, g, b = (colour >> 16) & 255, (colour >> 8) & 255, colour & 255
        assert min(r, g, b) > 200  # light, like the source title
        assert spans[0]["size"] >= 20

    def test_markdown_markers_are_not_printed(self):
        text = " ".join(s["text"] for s in _spans(_render_cover("**Điện tử công suất**").pdf_bytes))

        assert "*" not in text and "Điện tử công suất" in text

    def test_only_the_glyphs_are_erased_not_the_whole_box(self):
        from core.pdf_render.cleaner import inpaint_scan_image
        from core.pdf_render.geometry import Rect

        src = _cover_scan()
        out = inpaint_scan_image(src, [Rect(40, 60, 360, 145)], [], page_w=400, page_h=300)
        a = np.asarray(Image.open(BytesIO(src)).convert("RGB")).astype(int)
        b = np.asarray(Image.open(BytesIO(out)).convert("RGB")).astype(int)
        # between the glyph columns the streaks of the photo survive, not smoothed over
        rows = np.arange(66, 96)
        gap = b[66:96, 62:68].mean(axis=(1, 2))
        streak, plain = gap[rows % 3 == 0].mean(), gap[rows % 3 != 0].mean()
        assert streak - plain > 12
        # and the glyphs themselves are gone
        assert b[70:90, 46:54].min(axis=2).max() < 180


def _page_with_captioned_figure(
    *, caption="Figure 3. Source caption", hidden=False, baseline=168
) -> bytes:
    """A figure (a framed drawing) with its caption printed just under it."""
    doc = fitz.open()
    page = doc.new_page(width=300, height=260)
    if hidden:  # a searchable scan: the ink is an image, the words a hidden layer
        img = Image.new("RGB", (300, 260), "white")
        ImageDraw.Draw(img).rectangle((60, 40, 240, 150), outline="black", width=3)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=95)
        page.insert_image(page.rect, stream=buf.getvalue())
    else:
        page.draw_rect(fitz.Rect(60, 40, 240, 150), color=(0, 0, 0), width=2)
    page.insert_text((60, baseline), caption, fontsize=9, render_mode=3 if hidden else 0)
    data = doc.tobytes()
    doc.close()
    return data


def _render_captioned(source: bytes, elements: list) -> str:
    result = render_document_pdf(
        pages=[_page(300, 260)],
        elements=elements,
        original_pdf_bytes=source,
        pdf_mode="layout",
        text_kind="translation",
        lang="vi",
    )
    doc = fitz.open(stream=result.pdf_bytes, filetype="pdf")
    try:
        return doc[0].get_text().replace("\xa0", " ")
    finally:
        doc.close()


def _figure(text: str) -> dict:
    return {
        "page_number": 1,
        "label": "figure",
        "text_content": text,
        "bbox": {"x1": 60, "y1": 40, "x2": 240, "y2": 150},
    }


class TestFigureCaptionOnSourcePage:
    """Applications of Power Electronics p.120: Docling folds a caption into its figure
    (text only, the figure's box stops above it). The translated caption was never drawn
    and the page kept "Figure 3. FFDISM controller…" in English."""

    def test_the_translated_caption_replaces_the_source_one(self):
        text = _render_captioned(
            _page_with_captioned_figure(), [_figure("Hình 3. Chú thích đã dịch")]
        )
        assert "Hình 3" in text
        assert "Figure 3" not in text

    def test_on_a_searchable_scan_too(self):
        text = _render_captioned(
            _page_with_captioned_figure(hidden=True), [_figure("Hình 3. Chú thích đã dịch")]
        )
        assert "Hình 3" in text

    def test_a_caption_box_reaching_into_the_figure_box(self):
        """CERN-2015-003 p.10: the caption block starts with a blank line inside the figure."""
        figure = _figure("Hình 3. Chú thích đã dịch")
        figure["bbox"]["y2"] = 158
        source = _page_with_captioned_figure(caption=" \nFigure 3. Source caption", baseline=156)
        text = _render_captioned(source, [figure])
        assert "Hình 3" in text
        assert "Figure 3" not in text

    def test_a_caption_line_half_inside_the_figure_box(self):
        """CERN-2015-003 p.12: the figure's box covers the top half of "Fig. 6: …"."""
        figure = _figure("Hình 3. Chú thích đã dịch")
        figure["bbox"]["y2"] = 165
        text = _render_captioned(_page_with_captioned_figure(), [figure])
        assert "Hình 3" in text
        assert "Figure 3" not in text

    def test_a_caption_set_well_below_the_figure(self):
        """SMPC p.28: 25 pt of white between "Figure 1.2: …" and its figure."""
        figure = _figure("Hình 3. Chú thích đã dịch")
        figure["bbox"]["y2"] = 130
        text = _render_captioned(_page_with_captioned_figure(), [figure])
        assert "Hình 3" in text
        assert "Figure 3" not in text

    def test_a_caption_continued_on_a_line_the_body_text_owns(self):
        """Rozanov p.33: Docling read the caption's second line as a text element."""
        doc = fitz.open()
        page = doc.new_page(width=300, height=260)
        page.draw_rect(fitz.Rect(60, 40, 240, 150), color=(0, 0, 0), width=2)
        page.insert_text((60, 168), "Figure 3. Source caption\na - first part", fontsize=9)
        source = doc.tobytes()
        doc.close()
        body = {
            "page_number": 1,
            "label": "text",
            "text_content": "a - phần đầu",
            "bbox": {"x1": 60, "y1": 171, "x2": 240, "y2": 182},
        }
        text = _render_captioned(source, [_figure("Hình 3. Chú thích đã dịch"), body])
        assert "Hình 3" in text
        assert "Figure 3" not in text
        assert "phần đầu" in text

    def test_a_caption_whose_label_is_a_line_of_its_own(self):
        """Applications of Power Electronics p.25: "Figure 5." sits left of the figure,
        its text runs on as a separate line of the same row."""
        doc = fitz.open()
        page = doc.new_page(width=300, height=260)
        page.draw_rect(fitz.Rect(120, 40, 240, 150), color=(0, 0, 0), width=2)
        page.insert_text((20, 168), "Figure 3.", fontsize=9)
        page.insert_text((68, 168), "Input current waveforms of the converter", fontsize=9)
        source = doc.tobytes()
        doc.close()
        figure = _figure("Hình 3. Dạng sóng dòng điện")
        figure["bbox"]["x1"] = 120
        text = _render_captioned(source, [figure])
        assert "Hình 3" in text
        assert "Figure 3" not in text
        assert "Input current" not in text

    def test_a_figure_without_a_caption_leaves_the_page_text_alone(self):
        text = _render_captioned(_page_with_captioned_figure(), [_figure("(img_content)[figure]")])
        assert "Figure 3. Source caption" in text

    def test_a_caption_of_another_number_is_not_taken(self):
        text = _render_captioned(
            _page_with_captioned_figure(caption="Figure 4. Another caption"),
            [_figure("Hình 3. Chú thích đã dịch")],
        )
        assert "Figure 4. Another caption" in text

    def test_a_table_caption_above_the_table_is_replaced(self):
        doc = fitz.open()
        page = doc.new_page(width=300, height=260)
        page.insert_text((40, 40), "Table 1. Source caption", fontsize=9)
        page.draw_rect(fitz.Rect(40, 50, 260, 150), color=(0, 0, 0), width=1)
        page.insert_text((50, 80), "Switch", fontsize=9)
        source = doc.tobytes()
        doc.close()
        table = {
            "page_number": 1,
            "label": "table",
            "text_content": "Bảng 1. Chú thích\n\n| Công tắc | Tín hiệu |\n|---|---|\n| S1 | 0 |",
            "bbox": {"x1": 40, "y1": 50, "x2": 260, "y2": 150},
        }
        text = _render_captioned(source, [table])
        assert "Bảng 1" in text
        assert "Table 1" not in text
