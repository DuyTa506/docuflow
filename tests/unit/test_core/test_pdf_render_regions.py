"""PageScene column / region classification."""

from core.pdf_render.geometry import PageMeta, Rect
from core.pdf_render.regions import build_page_scene, classify_role
from core.spatial.grouping import detect_columns_projection, group_into_lines, group_lines_to_blocks


def _elem(x1, y1, x2, y2, text, label="text", seq=0):
    return {
        "label": label,
        "text_content": text,
        "sequence_order": seq,
        "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        "page_number": 1,
    }


class TestClassifyRole:
    def test_narrow_vertical_is_passthrough(self):
        role = classify_role("text", "abc", Rect(10, 100, 16, 300), 595, 842)
        assert role == "vertical"

    def test_caption_from_text(self):
        role = classify_role("text", "Figure 3: pipeline", Rect(50, 400, 400, 420), 595, 842)
        assert role == "caption"


class TestTwoColumnScene:
    def test_does_not_merge_across_gutter(self):
        meta = PageMeta(page_number=1, width=595, height=842, image_width=595, image_height=842)
        elements = [
            _elem(40, 80, 250, 200, "Left column paragraph one.", seq=0),
            _elem(320, 80, 540, 200, "Right column paragraph one.", seq=1),
            _elem(40, 220, 250, 360, "Left column paragraph two.", seq=2),
            _elem(320, 220, 540, 360, "Right column paragraph two.", seq=3),
        ]
        scene = build_page_scene(elements, meta, source_hint="docling")
        assert len(scene.columns) >= 2
        left = [r for r in scene.regions if r.bbox.cx < 300]
        right = [r for r in scene.regions if r.bbox.cx > 300]
        assert left and right
        assert {r.column_index for r in left} != {r.column_index for r in right}

    def test_full_width_title_excluded_from_column_histogram(self):
        elems = [
            {
                "bbox_x1": 40,
                "bbox_y1": 40,
                "bbox_x2": 555,
                "bbox_y2": 70,
                "label": "title",
            },
            {
                "bbox_x1": 40,
                "bbox_y1": 100,
                "bbox_x2": 250,
                "bbox_y2": 400,
                "label": "text",
            },
            {
                "bbox_x1": 320,
                "bbox_y1": 100,
                "bbox_x2": 540,
                "bbox_y2": 400,
                "label": "text",
            },
        ]
        cols = detect_columns_projection(elems, 595)
        assert len(cols) == 2


class TestCenterGapFallback:
    def test_tight_gutter_two_column_page(self):
        elems = [
            {"bbox_x1": 37, "bbox_y1": 60, "bbox_x2": 292, "bbox_y2": 160, "label": "text"},
            {"bbox_x1": 303, "bbox_y1": 60, "bbox_x2": 558, "bbox_y2": 220, "label": "text"},
            {"bbox_x1": 37, "bbox_y1": 170, "bbox_x2": 292, "bbox_y2": 270, "label": "text"},
            {"bbox_x1": 303, "bbox_y1": 230, "bbox_x2": 558, "bbox_y2": 400, "label": "text"},
        ]
        cols = detect_columns_projection(elems, 595)
        assert len(cols) == 2
        assert cols[0].x2 < 320
        assert cols[1].x1 > 280


class TestDuplicateRegionDrop:
    def test_later_exact_copy_is_removed(self):
        meta = PageMeta(page_number=1, width=595, height=842, image_width=595, image_height=842)
        text = "However, producing SQL queries requires computational expertise and time to learn a new database. " * 3
        elements = [
            _elem(303, 60, 558, 230, text, seq=0),
            _elem(37, 640, 292, 760, text, seq=1),
        ]
        scene = build_page_scene(elements, meta, source_hint="docling")
        hits = [r for r in scene.regions if "producing SQL" in r.text]
        assert len(hits) == 1
        assert hits[0].bbox.y0 < 100
        blanks = [r for r in scene.regions if not r.text and r.bbox.y0 > 500]
        assert blanks


class TestGroupLinesNeverCrossesColumns:
    def test_interleaved_lines_stay_split(self):
        lines = group_into_lines(
            [
                {"bbox_x1": 40, "bbox_y1": 80, "bbox_x2": 250, "bbox_y2": 100, "label": "text"},
                {"bbox_x1": 320, "bbox_y1": 80, "bbox_x2": 540, "bbox_y2": 100, "label": "text"},
                {"bbox_x1": 40, "bbox_y1": 110, "bbox_x2": 250, "bbox_y2": 130, "label": "text"},
                {"bbox_x1": 320, "bbox_y1": 110, "bbox_x2": 540, "bbox_y2": 130, "label": "text"},
            ]
        )
        # Two columns on the same baseline may share a line group; block
        # grouping must still split by x-overlap.
        blocks = group_lines_to_blocks(lines)
        xs = [b.bbox["x1"] for b in blocks]
        assert min(xs) < 100
        assert max(xs) > 250


class TestGroupIntoLinesUsesOverlap:
    """Paragraph-level OCR boxes that merely touch are not one line: chaining
    them put «Процессор…» before «Прерывание по вводу-выводу» (Ru_Designing)."""

    def test_touching_stacked_paragraphs_are_separate_lines(self):
        stacked = [
            {"bbox_x1": 166, "bbox_y1": 612, "bbox_x2": 464, "bbox_y2": 647},
            {"bbox_x1": 190, "bbox_y1": 649, "bbox_x2": 407, "bbox_y2": 667},
            {"bbox_x1": 166, "bbox_y1": 671, "bbox_x2": 465, "bbox_y2": 706},
        ]
        assert len(group_into_lines(stacked)) == 3

    def test_words_on_one_baseline_share_a_line(self):
        words = [
            {"bbox_x1": 10, "bbox_y1": 100, "bbox_x2": 50, "bbox_y2": 112},
            {"bbox_x1": 55, "bbox_y1": 101, "bbox_x2": 90, "bbox_y2": 113},
            {"bbox_x1": 95, "bbox_y1": 97, "bbox_x2": 110, "bbox_y2": 105},  # superscript
        ]
        assert len(group_into_lines(words)) == 1


class TestLabelsBesideEquations:
    """Power Topologies Handbook p.112: a label column ("FETs on, increasing current:")
    with one equation image to the right of each label. The labels of a section were
    merged into one tall block; the next section, with the same labels, then made
    that block look like a duplicate, so it was masked white and left empty."""

    META = PageMeta(page_number=112, width=850, height=1100, image_width=850, image_height=1100)
    LABELS = [
        "Các FET đang ở trạng thái dẫn (on), dòng điện tăng dần:",
        "Thời gian khử từ:",
        "Các FET ở trạng thái tắt, dòng điện giảm dần:",
    ]

    def _section(self, top, seq):
        out = []
        for i, label in enumerate(self.LABELS):
            y = top + 45 * i
            out.append(_elem(160, y, 360, y + 20, label, seq=seq + 2 * i))
            out.append(_elem(394, y - 4, 560, y + 28, "\\[ t_{1}=t_{2} \\]", "equation", seq + 2 * i + 1))
        return out

    def test_every_label_keeps_its_own_row_and_text(self):
        elements = self._section(260, 0) + self._section(706, 10)

        scene = build_page_scene(elements, self.META, source_hint="ocr")

        bodies = sorted((r for r in scene.regions if r.role == "body"), key=lambda r: r.bbox.y0)
        assert [r.text for r in bodies] == self.LABELS * 2

    def test_formula_rows_are_not_merged(self):
        rows = [
            "FET dẫn, dòng điện tăng: \\( t_{1} = \\frac{1}{f_{switch}} \\)",
            "FET ngắt, dòng điện giảm: \\( t_{2} = \\frac{1}{f_{switch}} - t_{1} \\)",
            "Dòng điện từ hóa: \\( I_{mag} = \\frac{V_{in} \\cdot t_{1}}{L_{p}} \\)",
        ]
        elements = [_elem(160, 259 + 37 * i, 519, 282 + 37 * i, t, seq=i) for i, t in enumerate(rows)]

        scene = build_page_scene(elements, self.META, source_hint="ocr")

        assert sorted(r.text for r in scene.regions) == sorted(rows)


def test_prose_beside_a_figure_is_not_a_formula_list():
    """Only equations make a row list; lines wrapping around a figure stay prose."""
    meta = PageMeta(page_number=1, width=850, height=1100, image_width=850, image_height=1100)
    lines = ["The converter shown at the right operates in", "continuous mode when the load is high."]
    elements = [_elem(160, 260 + 22 * i, 360, 280 + 22 * i, t, seq=i) for i, t in enumerate(lines)]
    elements.append(_elem(394, 255, 700, 320, "", "image", 9))

    scene = build_page_scene(elements, meta, source_hint="ocr")

    bodies = [r for r in scene.regions if r.role == "body"]
    assert len(bodies) == 1 and not bodies[0].extra.get("row")
    assert bodies[0].bbox.x1 == 360
