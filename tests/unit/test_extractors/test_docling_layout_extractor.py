"""Tests for Docling layout-preserving PDF extraction."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from core.models import UnifiedElement
from services.extractors.docling_layout_extractor import (
    DoclingLayoutExtractor,
    _build_caption_map,
    _clean_figure_text,
    _figure_display_text,
    _formula_text,
    _is_tiny_picture,
    _map_element_type,
    prov_bbox_to_top_left,
)

PDF_PATH = Path(__file__).resolve().parents[3] / "2511.19575v2.pdf"


class TestConvertPipelineOptions:
    def test_images_scale_passed_from_settings(self):
        """Regression: confirmed live that Docling's own images_scale default
        (1.0, ~72dpi-equivalent) produces visibly blurry figure/chart crops
        (405x354px for a chart with data labels) once embedded in DOCX/PDF
        exports -- settings.docling_images_scale must reach PdfPipelineOptions."""
        from unittest.mock import MagicMock, patch

        ext = DoclingLayoutExtractor("/fake/path.pdf")

        with (
            patch("docling.datamodel.pipeline_options.PdfPipelineOptions") as mock_opts,
            patch("docling.document_converter.DocumentConverter") as mock_converter_cls,
            patch("docling.document_converter.PdfFormatOption"),
        ):
            mock_converter_cls.return_value.convert.return_value = MagicMock(
                document=MagicMock(pages={})
            )
            with patch.object(ext, "_build_page_cache"):
                ext.convert()

        _, kwargs = mock_opts.call_args
        from config.settings import settings

        assert kwargs["images_scale"] == settings.docling_images_scale
        accelerator = kwargs["accelerator_options"]
        assert str(accelerator.device) == settings.docling_device
        assert accelerator.num_threads == settings.docling_num_threads
        table_options = kwargs["table_structure_options"]
        assert table_options.mode.value == settings.docling_table_mode
        assert kwargs["do_formula_enrichment"] is False


class TestConverterIsSharedAcrossDocuments:
    """Each document built its own DocumentConverter, so every extraction paid
    the Docling model load (~1 s, ~1.5 GB RSS per concurrent document) again.
    Docling's StandardPdfPipeline is thread-safe per convert() call, so one
    converter per option set serves every document in the worker."""

    def test_two_documents_share_one_converter(self):
        from unittest.mock import patch

        import services.extractors.docling_layout_extractor as mod

        # Patch the builder, not Docling's classes: newer Docling validates
        # PdfFormatOption with isinstance() against its own types.
        with (
            patch.dict(mod._shared_converters, clear=True),
            patch.object(
                DoclingLayoutExtractor, "_new_converter", side_effect=lambda: object()
            ) as build,
        ):
            first = DoclingLayoutExtractor("/fake/a.pdf")._build_converter()
            second = DoclingLayoutExtractor("/fake/b.pdf")._build_converter()

        assert first is second
        assert build.call_count == 1

    def test_changed_options_build_a_new_converter(self):
        from unittest.mock import patch

        import services.extractors.docling_layout_extractor as mod
        from config.settings import settings

        with (
            patch.dict(mod._shared_converters, clear=True),
            patch.object(DoclingLayoutExtractor, "_new_converter", side_effect=lambda: object()),
        ):
            first = DoclingLayoutExtractor("/fake/a.pdf")._build_converter()
            with patch.object(settings, "docling_table_mode", "accurate"):
                second = DoclingLayoutExtractor("/fake/b.pdf")._build_converter()

        assert first is not second


class TestBboxHelpers:
    def test_prov_bbox_to_top_left(self):
        bbox = SimpleNamespace(l=10.0, t=800.0, r=100.0, b=780.0)
        out = prov_bbox_to_top_left(bbox, page_height=841.89)
        assert out["x1"] == 10.0
        assert out["x2"] == 100.0
        assert out["y1"] == pytest.approx(41.89, abs=0.01)
        assert out["y2"] == pytest.approx(61.89, abs=0.01)

    def test_map_element_type(self):
        assert _map_element_type("table", None) == "table"
        assert _map_element_type("picture", None) == "figure"
        assert _map_element_type("formula", None) == "equation"
        assert _map_element_type("section_header", 2) == "heading"
        assert _map_element_type("text", None) == "text"


class TestFigureHelpers:
    def test_clean_figure_text_strips_html_and_markdown_image(self):
        raw = (
            "Figure 1: Chart\n\n"
            "<!-- Image not available -->\n"
            "![Image](data:image/png;base64,abc)"
        )
        assert _clean_figure_text(raw) == "Figure 1: Chart"

    def test_figure_display_text_prefers_caption(self):
        assert _figure_display_text("Figure 2: Architecture", "noise") == "Figure 2: Architecture"

    def test_figure_display_text_placeholder_when_empty(self):
        assert _figure_display_text("", "<!-- missing -->") == "(img_content)[figure]"

    def test_is_tiny_picture(self):
        assert _is_tiny_picture(30, 20, 40) is True
        assert _is_tiny_picture(405, 354, 40) is False


class TestCaptionAndFormulaHelpers:
    def test_build_caption_map(self):
        caption = SimpleNamespace(
            label=SimpleNamespace(value="caption"),
            parent=SimpleNamespace(cref="#/pictures/1"),
            text="Figure 1: Example.",
            prov=[SimpleNamespace(page_no=1, bbox=SimpleNamespace(l=0, t=0, r=1, b=1))],
        )

        class FakeDoc:
            def iterate_items(self):
                yield caption, 0

            def export_to_markdown(self, _item):
                return ""

        assert _build_caption_map(FakeDoc()) == {"#/pictures/1": "Figure 1: Example."}

    def test_formula_text_uses_orig_when_text_empty(self):
        item = SimpleNamespace(text="", latex=None, orig="L = α + β")
        assert _formula_text(item, None) == "L = α + β"

    def test_figure_unified_element_maps_to_figure_label(self):
        elem = UnifiedElement(
            element_type="figure",
            text="Figure 1: Chart",
            page_number=1,
            order=0,
            source="docling_layout",
            image_bytes_b64="abc",
        )
        assert elem.to_layout_element_dict()["label"] == "figure"


@pytest.mark.slow
@pytest.mark.skipif(not PDF_PATH.is_file(), reason="2511.19575v2.pdf not in repo root")
class TestDoclingLayoutExtractorIntegration:
    @pytest.fixture(scope="class")
    def extractor(self):
        ext = DoclingLayoutExtractor(str(PDF_PATH))
        ext.convert()
        return ext

    def test_page1_has_title_not_chart_fragments(self, extractor):
        md = extractor.page_markdown(1)
        assert "HunyuanOCR Technical Report" in md
        assert "Abstract" in md
        assert "\n55\n" not in md

    def test_page2_starts_with_proper_flow(self, extractor):
        md = extractor.page_markdown(2)
        assert "Introduction" in md
        assert not md.lstrip().startswith("data and, for the first time")

    def test_page3_has_table_structure(self, extractor):
        md = extractor.page_markdown(3)
        assert "|" in md
        assert "Model Type" in md or "Model Name" in md
        elements = extractor.extract_page(3)
        assert any(e.element_type == "table" for e in elements)

    def test_reading_order_elements(self, extractor):
        p1 = extractor.extract_page(1)
        assert p1
        assert p1[0].source == "docling_layout"
        headings = [e for e in p1 if e.element_type == "heading"]
        assert any("HunyuanOCR" in e.text for e in headings)

    def test_figures_extracted_with_images_and_captions(self, extractor):
        all_elems = []
        for pn in range(1, extractor.total_pages + 1):
            all_elems.extend(extractor.extract_page(pn))
        figures = [e for e in all_elems if e.element_type == "figure"]
        assert len(figures) >= 30
        with_pixels = [e for e in figures if e.image_bytes_b64]
        assert len(with_pixels) >= 25
        with_caption = [e for e in figures if e.text.startswith("Figure")]
        assert len(with_caption) >= 3

    def test_formulas_extracted(self, extractor):
        all_elems = []
        for pn in range(1, extractor.total_pages + 1):
            all_elems.extend(extractor.extract_page(pn))
        equations = [e for e in all_elems if e.element_type == "equation"]
        assert len(equations) >= 1
        assert equations[0].text.startswith("$$")

    def test_page1_main_figure_has_caption_and_image(self, extractor):
        figures = [e for e in extractor.extract_page(1) if e.element_type == "figure"]
        assert figures
        main = max(figures, key=lambda e: (e.image_width or 0) * (e.image_height or 0))
        assert "Figure 1" in main.text
        assert main.image_bytes_b64
        assert (main.image_width or 0) > 200


class TestParagraphAcrossPages:
    """Docling gives a paragraph that runs over a page break its whole text on every
    page it touches. On a book of 478 pages, 61 paragraphs were printed twice and the
    translation PDF hid 33k characters it had no room for."""

    FULL = (
        "Several other manuscripts are also amalgamated with literature to meet the "
        "demand of power. Fault tolerant control is reviewed in [12], while the "
        "classiﬁcation of inverters is described in detail in Section 2."
    )

    def test_each_page_keeps_only_its_own_part(self):
        from services.extractors.docling_layout_extractor import split_across_pages

        page1 = "Several other manuscripts are also amalgamated with litera-\nture to meet the"
        page2 = "demand of power. Fault tolerant control is reviewed in [12], while the\nclassification of inverters is described in detail in Section 2."

        parts = split_across_pages(self.FULL, [page1, page2])

        assert parts == [
            "Several other manuscripts are also amalgamated with literature to meet the",
            "demand of power. Fault tolerant control is reviewed in [12], while the "
            "classiﬁcation of inverters is described in detail in Section 2.",
        ]

    def test_without_a_text_layer_the_split_follows_the_box_heights(self):
        from services.extractors.docling_layout_extractor import split_across_pages

        parts = split_across_pages(self.FULL, ["", ""], weights=[1.0, 3.0])

        assert " ".join(parts) == self.FULL
        assert len(parts[0]) < len(parts[1])
        assert not parts[0].endswith(" ") and parts[0].split()[-1] in self.FULL.split()

    def test_the_extractor_gives_each_page_its_part(self):
        from services.extractors.docling_layout_extractor import DoclingLayoutExtractor

        def prov(page, top, bottom):
            return SimpleNamespace(
                page_no=page, bbox=SimpleNamespace(l=50, t=800 - top, r=500, b=800 - bottom)
            )

        item = SimpleNamespace(
            label=SimpleNamespace(value="text"),
            text=self.FULL,
            prov=[prov(1, 700, 780), prov(2, 60, 120)],
        )

        class FakeDoc:
            pages = {n: SimpleNamespace(size=SimpleNamespace(height=800.0)) for n in (1, 2)}

            def iterate_items(self):
                yield item, 1

        ext = DoclingLayoutExtractor.__new__(DoclingLayoutExtractor)
        ext._document, ext._fitz_doc, ext.file_path = FakeDoc(), None, "x.pdf"
        layer = {1: "Several other manuscripts are also amalgamated with literature to meet the"}
        ext._layer_text = lambda page_no, bbox: layer.get(page_no, "rest of it")
        ext._build_page_cache()

        assert ext._elements_by_page[1][0].text == layer[1]
        assert ext._elements_by_page[2][0].text.startswith("demand of power.")
