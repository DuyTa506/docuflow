"""Math printed as source in the Lần 3 exports (09-12-2026).

OCR writes inline math as `\\( V_{in} \\)`; the DOCX splitter only knew `$...$`, so the
OCR and translation DOCX of every book printed the delimiters and the TeX. Translations
and digests write `$di/dt$`, `$D > 0.5$`, `$0.3$`: no LaTeX command, so they were taken
for prices and printed with their dollars. Pandoc's rule tells the two apart: an opening
`$` is followed by a non-space, a closing `$` is not followed by a digit.
"""

import pytest
from docx import Document

from utils.markdown_docx import _add_inline_runs, _add_latex_text_fallback
from utils.markdown_pandoc import is_pandoc_available
from utils.math_omml import inline_math_to_plain, latex_to_plain


def _text(paragraph) -> str:
    w = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
    return "".join(t.text or "" for t in paragraph._element.iter(w))


def _render(src: str):
    p = Document().add_paragraph()
    _add_inline_runs(p, src)
    return p


class TestDocxParenthesisMath:
    def test_ocr_inline_math_loses_its_delimiters(self):
        text = _text(_render(r"Điện áp đầu vào \( V_{in} \) và đầu ra \( V_{out} \)"))
        assert "\\(" not in text and "\\)" not in text
        assert "V" in text and "in" in text

    def test_ocr_display_math_loses_its_delimiters(self):
        text = _text(_render(r"Ta có \[ x^{2} + y^{2} \] với mọi x"))
        assert "\\[" not in text and "\\]" not in text


class TestDollarSpansWithoutCommands:
    @pytest.mark.parametrize(
        "src, kept",
        [
            ("giới hạn $di/dt$ khi bật", "di/dt"),
            ("khi $D > 0.5$ thì", "D > 0.5"),
            ("hệ số cửa sổ là $0.3$.", "0.3"),
            ("về $1/4$ giá trị cực đại", "1/4"),
        ],
    )
    def test_docx_prints_the_formula_without_dollars(self, src, kept):
        text = _text(_render(src))
        assert "$" not in text
        assert kept.replace(" ", "") in text.replace(" ", "")

    @pytest.mark.parametrize(
        "src, expected",
        [
            ("giới hạn $di/dt$ khi bật", "giới hạn di/dt khi bật"),
            ("khi $D > 0.5$ thì", "khi D > 0.5 thì"),
            ("hệ số cửa sổ là $0.3$.", "hệ số cửa sổ là 0.3."),
        ],
    )
    def test_pdf_text_drops_the_dollars(self, src, expected):
        assert inline_math_to_plain(src) == expected

    @pytest.mark.parametrize("src", ["giá $5 và $10", "từ $5 đến $20 mỗi tháng", "US$ 5 và $ 6"])
    def test_prices_keep_their_dollars(self, src):
        assert inline_math_to_plain(src) == src
        assert _text(_render(src)) == src


class TestPlainSymbols:
    @pytest.mark.parametrize(
        "src, expected",
        [
            (r"\eta", "η"),
            (r"\psi_s", "ψₛ"),
            (r"\xi", "ξ"),
            (r"\Phi", "Φ"),
            (r"a \cdots b", "a ⋯ b"),
        ],
    )
    def test_greek_and_dots_read_as_symbols(self, src, expected):
        assert latex_to_plain(src) == expected

    def test_fallback_runs_leave_no_tex_commands(self):
        p = Document().add_paragraph()
        _add_latex_text_fallback(p, r"\frac{\delta V_{o}}{V_{o}} = \frac{5(1-d)}{T_{o}}")
        text = _text(p)
        assert "\\" not in text and "frac" not in text
        assert "δ" in text


def test_ocr_padded_tex_span_is_still_math():
    assert inline_math_to_plain(r"Intel $ ^{®} $ Xeon") == "Intel ^® Xeon"
    assert "$" not in _text(_render(r"Intel $ ^{®} $ Xeon"))


class TestSecondPass:
    """What the rescan after the first fix still found (09-12-2026)."""

    @pytest.mark.parametrize(
        "src, expected",
        [
            (r"bằng $$\Gamma_{h}=\frac{J_{h}}{J}$$ với", "bằng Γₕ=Jₕ/J với"),
            (r"hàm \[ k_{1}=\frac{1}{R_{2}} \] Từ", "hàm k₁=1/R₂ Từ"),
        ],
    )
    def test_display_math_in_pdf_text_reads_as_symbols(self, src, expected):
        assert inline_math_to_plain(src) == expected

    def test_nested_subscript_fallback_keeps_no_tex(self):
        p = Document().add_paragraph()
        _add_latex_text_fallback(p, r"I_{D_{1},avg} = I_{out}")
        text = _text(p)
        assert "_" not in text and "{" not in text
        assert text.replace(" ", "").startswith("ID")

    def test_ocr_heading_math_loses_its_delimiters(self):
        from utils.markdown_docx import render_layout_elements_to_docx
        from utils.translation_elements import TranslatedElementView

        doc = Document()
        el = TranslatedElementView(
            label="sub_title",
            text_content=r"3.2. Inductor \( L_{1} \)",
            page_number=1,
            bbox_x1=0,
            bbox_y1=0,
            bbox_x2=100,
            bbox_y2=10,
        )
        render_layout_elements_to_docx(doc, [el])
        text = "".join(p.text for p in doc.paragraphs)
        assert "\\(" not in text and "L₁" in text


class TestDigestFields:
    def test_keyword_display_drops_tex(self):
        from utils.digest_format import collapse_bilingual_display

        out = collapse_bilingual_display(r"nghịch lưu Class EF/ $\Phi$ (Class EF/ $\Phi$ inverter)")
        assert "$" not in out and "\\" not in out and "Φ" in out

    def test_chapter_title_drops_tex(self):
        from utils.digest_format import plain_text

        assert plain_text(r"Bộ lọc $LC$ và $\omega_{0}$") == "Bộ lọc LC và ω₀"

    def test_catalog_items_drop_tex(self):
        from utils.digest_format import join_catalog_items

        assert join_catalog_items([r"Điều khiển $\alpha\beta$", "Lý thuyết"]) == (
            "Điều khiển αβ; Lý thuyết"
        )


class TestRunTogetherCommands:
    """OCR writes `V_{in}\\cdotn_{s}` with no space: the command is a prefix of the token."""

    @pytest.mark.parametrize(
        "src, expected",
        [
            (r"V\cdotns", "V·ns"),
            (r"\left( x \right)", "( x )"),
            (r"a \leftarrow b", "a ← b"),
            (r"a \cdots b", "a ⋯ b"),
            (r"a \leftrightarrow b", "a ↔ b"),
            (r"x \in X, a \infty", "x ∈ X, a ∞"),
            (r"\inf A \newline", r"inf A \newline"),
        ],
    )
    def test_symbols(self, src, expected):
        from utils.math_omml import replace_latex_commands

        assert replace_latex_commands(src) == expected

    def test_a_broken_fraction_leaves_no_command(self):
        from utils.math_omml import latex_symbols_to_unicode

        assert "\\" not in latex_symbols_to_unicode(r"t2=\fracL1· L2")


class TestBareTexInTables:
    """OCR table cells hold TeX with no delimiters: `t_{gd}`, `T_{j} = 25 C` (AB5091 p.39)."""

    def test_docx_cell_scripts_become_runs(self):
        text = _text(_render("Chip t_{gd} khi T_{j} = 25 C và V_{DRM}"))
        assert "_{" not in text and "{" not in text
        assert "Chip" in text and "= 25 C" in text

    def test_pdf_cell_scripts_read_as_symbols(self):
        assert inline_math_to_plain("T_{j} = 130 C, x^{2}") == "Tⱼ = 130 C, x²"

    def test_prose_with_underscores_is_left_alone(self):
        assert inline_math_to_plain("file my_name và a_b") == "file my_name và a_b"


def test_spacing_and_stray_backslashes_leave_no_tex():
    from utils.math_omml import latex_symbols_to_unicode

    out = latex_symbols_to_unicode(r"\Ψα r = L i \\ \Ψβ r.\quad x\;y\qquad (1.2)")
    assert "\\" not in out and "Ψα" in out and "(1.2)" in out


class TestLibreOfficeSafeOperators:
    """LibreOffice reads OMML through StarMath, where `<` `<` and a bare `|K|` print "¿":
    the digest PDF showed `δv = … <¿1` (SMPC)."""

    @pytest.mark.parametrize(
        "src, expected",
        [
            ("a<<1", r"a\ll 1"),
            ("a >> b", r"a \gg  b"),
            ("|K| = 2", r"\left|K\right| = 2"),
            (r"\left| x \right|", r"\left| x \right|"),
            ("P(A|B)", "P(A|B)"),
        ],
    )
    def test_sanitize(self, src, expected):
        from utils.math_omml import sanitize_latex_fragment

        assert sanitize_latex_fragment(src) == expected


class TestThirdPass:
    """What the rescan of the rebuilt Lần 3 exports still found (09-12-2026)."""

    def test_escaped_newline_is_not_the_n_of_nu(self):
        # soukaina p.?: a table cell "\( \nu_{2} \)" printed "\(" / "u2 \)" on two lines.
        from utils.math_omml import unescape_literal_newlines

        assert unescape_literal_newlines(r"\( \nu_{2} \) a\nb") == "\\( \\nu_{2} \\) a\nb"
        assert unescape_literal_newlines(r"x \neq y\r\nZ") == "x \\neq y\nZ"

    @pytest.mark.skipif(not is_pandoc_available(), reason="equations are typeset by pandoc")
    def test_table_cell_with_nu_renders_as_math(self):
        from docx import Document as D

        from utils.markdown_docx import _set_grid_cell

        cell = D().add_table(rows=1, cols=1).cell(0, 0)
        _set_grid_cell(cell, r"\( \nu_{2} \)", header=False)
        p = cell.paragraphs[0]
        assert "\\" not in _text(p) and len(cell.paragraphs) == 1
        assert "oMath" in p._element.xml and "ν" in p._element.xml

    @pytest.mark.parametrize(
        "src, expected",
        [
            (r"Eon = \int v \cdot i dt", "Eon = ∫ v · i dt"),
            (r"P = UI \cos φ", "P = UI cos φ"),
            (r"4.0963 \times 106 iterations", "4.0963 × 106 iterations"),
            (r"LA=33 \muH và C = 2200 \muF", "LA=33 µH và C = 2200 µF"),
            (r"q2\left(\theta_{ON}^{+}\right) 0.5 mV", "q2(θ_ON⁺) 0.5 mV"),
        ],
    )
    def test_bare_commands_in_prose_read_as_symbols(self, src, expected):
        assert inline_math_to_plain(src) == expected
        assert "\\" not in _text(_render(src))

    def test_prose_backslashes_that_are_not_tex_stay(self):
        assert inline_math_to_plain(r"C:\Users\data và \foo") == r"C:\Users\data và \foo"

    def test_a_lone_frac_is_dropped(self):
        from utils.math_omml import latex_symbols_to_unicode

        assert "frac" not in latex_symbols_to_unicode(r"&=\frac{L2s+Z(s)}{L1L2C1s3")

    def test_nested_braces_in_a_bare_script(self):
        assert inline_math_to_plain(r"Magnet I_{\text{out}} [A]") == "Magnet I_out [A]"

    @pytest.mark.parametrize("src, kept", [("$Vref$", "Vref"), ("$K = 2L/RTS$", "K = 2L/RTS")])
    def test_identifiers_between_dollars_are_math(self, src, kept):
        assert inline_math_to_plain(src) == kept

    @pytest.mark.parametrize("src", ["between $and the$ end", "1000 $/kWh"])
    def test_lowercase_words_between_dollars_stay(self, src):
        assert inline_math_to_plain(src) == src
