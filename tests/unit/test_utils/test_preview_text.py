"""Unit tests for preview text helpers."""

from utils.preview_text import page_range, preview_flat_text, preview_translated_elements


class TestPreviewFlatText:
    def test_no_preview_returns_full(self):
        text = "a" * 10000
        out, truncated = preview_flat_text(text, None)
        assert out == text
        assert truncated is False

    def test_preview_truncates_long_text(self):
        text = "x" * 10000
        out, truncated = preview_flat_text(text, 2, chars_per_page=100)
        assert truncated is True
        assert len(out) < len(text)


class TestPreviewTranslatedElements:
    def test_filters_by_page_number(self):
        elements = [
            {"page_number": 1, "text_content": "Page one"},
            {"page_number": 2, "text_content": "Page two"},
            {"page_number": 3, "text_content": "Page three"},
        ]
        out, truncated = preview_translated_elements(elements, 2)
        assert "Page three" not in out
        assert truncated is True


SEP = "\n\n---\n\n"


class TestPreviewFlatTextPageBreaks:
    """Text assembled from pages carries `---` breaks; cut on them, not mid-sentence."""

    def test_cuts_at_the_nth_page_break(self):
        text = SEP.join(f"Page {i} " + "word " * 900 for i in range(1, 8))
        out, truncated = preview_flat_text(text, 5)
        assert truncated is True
        assert out == SEP.join(f"Page {i} " + "word " * 900 for i in range(1, 6)).rstrip()

    def test_short_pages_still_give_n_pages(self):
        text = SEP.join(f"Page {i}" for i in range(1, 30))
        out, truncated = preview_flat_text(text, 10)
        assert truncated is True
        assert out.count("---") == 9
        assert out.endswith("Page 10")

    def test_fewer_pages_than_requested_returns_all(self):
        text = SEP.join(["one", "two", "three"])
        out, truncated = preview_flat_text(text, 5)
        assert out == text
        assert truncated is False

    def test_break_with_single_newlines_is_recognised(self):
        text = "one\n---\ntwo\n---\nthree"
        out, truncated = preview_flat_text(text, 2)
        assert truncated is True
        assert "three" not in out and "two" in out

    def test_text_without_breaks_keeps_char_budget(self):
        text = "x" * 10000
        out, truncated = preview_flat_text(text, 2, chars_per_page=100)
        assert truncated is True
        assert out.startswith("x" * 200) and len(out) < 300


class TestPreviewTranslatedElementsPageBreaks:
    def test_pages_are_separated(self):
        elements = [
            {"page_number": 1, "text_content": "A1"},
            {"page_number": 1, "text_content": "A2"},
            {"page_number": 2, "text_content": "B1"},
            {"page_number": 3, "text_content": "C1"},
        ]
        out, truncated = preview_translated_elements(elements, 2)
        assert truncated is True
        assert out == "A1\n\nA2" + SEP + "B1"

    def test_full_output_is_separated_too(self):
        elements = [
            {"page_number": 1, "text_content": "A1"},
            {"page_number": 2, "text_content": "B1"},
        ]
        out, truncated = preview_translated_elements(elements, None)
        assert truncated is False
        assert out == "A1" + SEP + "B1"


class TestPreviewPageFrom:
    """`page_from` selects a window of pages, one page at a time for the viewer."""

    def test_flat_text_returns_only_the_requested_page(self):
        text = SEP.join(f"Page {i}" for i in range(1, 8))
        out, truncated = preview_flat_text(text, 1, page_from=3)
        assert out == "Page 3"
        assert truncated is True

    def test_flat_text_window_keeps_inner_separators(self):
        text = SEP.join(f"Page {i}" for i in range(1, 8))
        out, truncated = preview_flat_text(text, 2, page_from=2)
        assert out == "Page 2" + SEP + "Page 3"
        assert truncated is True

    def test_flat_text_last_page(self):
        text = SEP.join(f"Page {i}" for i in range(1, 8))
        out, truncated = preview_flat_text(text, 1, page_from=7)
        assert out == "Page 7"
        assert truncated is True

    def test_flat_text_past_the_end_is_empty(self):
        text = SEP.join(f"Page {i}" for i in range(1, 8))
        out, truncated = preview_flat_text(text, 1, page_from=9)
        assert out == ""
        assert truncated is True

    def test_flat_text_without_breaks_offsets_the_char_budget(self):
        text = "a" * 100 + "b" * 100 + "c" * 100
        out, truncated = preview_flat_text(text, 1, chars_per_page=100, page_from=2)
        assert out.startswith("b" * 100)
        assert "a" not in out and "c" not in out
        assert truncated is True

    def test_flat_text_without_breaks_past_the_end_is_empty(self):
        out, truncated = preview_flat_text("x" * 250, 1, chars_per_page=100, page_from=4)
        assert out == ""
        assert truncated is True

    def test_elements_filtered_by_page_range(self):
        elements = [
            {"page_number": 1, "text_content": "A1"},
            {"page_number": 2, "text_content": "B1"},
            {"page_number": 3, "text_content": "C1"},
        ]
        out, truncated = preview_translated_elements(elements, 1, page_from=2)
        assert out == "B1"
        assert truncated is True

    def test_elements_past_the_end_is_empty(self):
        elements = [{"page_number": 1, "text_content": "A1"}]
        out, truncated = preview_translated_elements(elements, 1, page_from=5)
        assert out == ""
        assert truncated is True


class TestPageRange:
    def test_full_document(self):
        assert page_range(1, None, 12) == (1, 12)

    def test_window_inside_document(self):
        assert page_range(3, 1, 12) == (3, 3)

    def test_window_clamped_to_last_page(self):
        assert page_range(11, 5, 12) == (11, 12)

    def test_past_the_end_has_no_last_page(self):
        assert page_range(20, 1, 12) == (20, None)

    def test_unknown_total_keeps_the_requested_window(self):
        assert page_range(2, 3, None) == (2, 4)
